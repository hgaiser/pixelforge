//! Vulkan objects for PyroWave: buffers, images, compute kernels and command
//! submission. Each object holds a clone of the context and frees itself when
//! dropped; the encoder and decoder wait for the GPU before they drop theirs.

use ash::vk;
use ash::vk::TaggedStructure;

use super::bitstream::{DECOMPOSITION_LEVELS, NUM_BANDS, NUM_COMPONENTS};
use super::device::SubgroupConfig;
use super::layout::Layout;
use crate::error::{PixelForgeError, Result};
use crate::sync::TimelinePoint;
use crate::video::TimelineChain;
use crate::video::find_memory_type;
use crate::vulkan::VideoContext;

/// The largest bands keep their coefficients in FP16, the smaller ones in
/// FP32, where precision matters most and the memory is negligible.
const FP16_LEVELS: u32 = 2;

/// Where a buffer lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Memory {
    /// GPU memory the CPU never touches.
    Device,
    /// Memory the CPU reads back: cached where the device has it.
    Readback,
    /// Memory the CPU writes and the GPU reads: in VRAM where the CPU can
    /// map it, in system memory otherwise.
    Upload,
}

/// A buffer and its memory, mapped unless it lives in [`Memory::Device`].
pub(crate) struct Buffer {
    context: VideoContext,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    mapped: *mut u8,
    coherent: bool,
}

// The mapping is only reached through `&self`/`&mut self`.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn new(
        context: &VideoContext,
        size: u64,
        usage: vk::BufferUsageFlags,
        memory: Memory,
    ) -> Result<Self> {
        let device = context.device();
        let info = vk::BufferCreateInfo::default()
            .size(size.max(4))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&info, None) }
            .map_err(PixelForgeError::vk("vkCreateBuffer"))?;
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };

        use vk::MemoryPropertyFlags as F;
        let preferences: &[F] = match memory {
            Memory::Device => &[F::DEVICE_LOCAL],
            Memory::Readback => &[
                F::HOST_VISIBLE | F::HOST_CACHED | F::HOST_COHERENT,
                F::HOST_VISIBLE | F::HOST_CACHED,
                F::HOST_VISIBLE | F::HOST_COHERENT,
            ],
            Memory::Upload => &[
                F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
                F::HOST_VISIBLE | F::HOST_COHERENT,
            ],
        };
        let props = context.memory_properties();
        let Some(type_index) = preferences
            .iter()
            .find_map(|&flags| find_memory_type(props, requirements.memory_type_bits, flags))
        else {
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(PixelForgeError::NoSuitableDevice(format!(
                "no memory type for a PyroWave {memory:?} buffer"
            )));
        };
        let coherent = props.memory_types[type_index as usize]
            .property_flags
            .contains(F::HOST_COHERENT);

        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(type_index);
        let device_memory = match unsafe { device.allocate_memory(&alloc, None) } {
            Ok(memory) => memory,
            Err(e) => {
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(PixelForgeError::vulkan("vkAllocateMemory", e));
            }
        };
        let mut this = Self {
            context: context.clone(),
            buffer,
            memory: device_memory,
            size,
            mapped: std::ptr::null_mut(),
            coherent,
        };
        unsafe { device.bind_buffer_memory(buffer, device_memory, 0) }
            .map_err(PixelForgeError::vk("vkBindBufferMemory"))?;
        if memory != Memory::Device {
            this.mapped = unsafe {
                device.map_memory(
                    device_memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )
            }
            .map_err(PixelForgeError::vk("vkMapMemory"))?
            .cast();
        }
        Ok(this)
    }

    fn range(&self) -> vk::MappedMemoryRange<'static> {
        vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(0)
            .size(vk::WHOLE_SIZE)
    }

    /// The buffer's contents, once the GPU has finished writing them.
    pub fn read(&self) -> Result<&[u8]> {
        assert!(!self.mapped.is_null(), "reading a device-only buffer");
        if !self.coherent {
            unsafe {
                self.context
                    .device()
                    .invalidate_mapped_memory_ranges(&[self.range()])
            }
            .map_err(PixelForgeError::vk("vkInvalidateMappedMemoryRanges"))?;
        }
        Ok(unsafe { std::slice::from_raw_parts(self.mapped, self.size as usize) })
    }

    /// Write `data` at `offset`, for the GPU's next submission to read.
    pub fn write(&mut self, offset: usize, data: &[u8]) -> Result<()> {
        assert!(!self.mapped.is_null(), "writing a device-only buffer");
        assert!(offset + data.len() <= self.size as usize);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.mapped.add(offset), data.len());
        }
        if !self.coherent {
            unsafe {
                self.context
                    .device()
                    .flush_mapped_memory_ranges(&[self.range()])
            }
            .map_err(PixelForgeError::vk("vkFlushMappedMemoryRanges"))?;
        }
        Ok(())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let device = self.context.device();
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// An image, its memory and the views made of it.
pub(crate) struct Image {
    context: VideoContext,
    pub image: vk::Image,
    memory: vk::DeviceMemory,
    views: Vec<vk::ImageView>,
}

impl Image {
    pub fn new(
        context: &VideoContext,
        format: vk::Format,
        (width, height): (u32, u32),
        mip_levels: u32,
        layers: u32,
        usage: vk::ImageUsageFlags,
    ) -> Result<Self> {
        let device = context.device();
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { device.create_image(&info, None) }
            .map_err(PixelForgeError::vk("vkCreateImage"))?;
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let Some(type_index) = find_memory_type(
            context.memory_properties(),
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) else {
            unsafe { device.destroy_image(image, None) };
            return Err(PixelForgeError::NoSuitableDevice(
                "no device-local memory for a PyroWave image".to_string(),
            ));
        };
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(type_index);
        let memory = match unsafe { device.allocate_memory(&alloc, None) } {
            Ok(memory) => memory,
            Err(e) => {
                unsafe { device.destroy_image(image, None) };
                return Err(PixelForgeError::vulkan("vkAllocateMemory", e));
            }
        };
        let this = Self {
            context: context.clone(),
            image,
            memory,
            views: Vec::new(),
        };
        unsafe { device.bind_image_memory(image, memory, 0) }
            .map_err(PixelForgeError::vk("vkBindImageMemory"))?;
        Ok(this)
    }

    /// A 2D view of the whole image, its components mapped by `components`.
    pub fn view_with(
        &mut self,
        format: vk::Format,
        components: vk::ComponentMapping,
    ) -> Result<vk::ImageView> {
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .components(components)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { self.context.device().create_image_view(&info, None) }
            .map_err(PixelForgeError::vk("vkCreateImageView"))?;
        self.views.push(view);
        Ok(view)
    }

    /// A view of one mip level and `layers` layers from `base_layer`.
    pub fn view(
        &mut self,
        format: vk::Format,
        view_type: vk::ImageViewType,
        level: u32,
        base_layer: u32,
        layers: u32,
    ) -> Result<vk::ImageView> {
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: level,
                level_count: 1,
                base_array_layer: base_layer,
                layer_count: layers,
            });
        let view = unsafe { self.context.device().create_image_view(&info, None) }
            .map_err(PixelForgeError::vk("vkCreateImageView"))?;
        self.views.push(view);
        Ok(view)
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        let device = self.context.device();
        unsafe {
            for &view in &self.views {
                device.destroy_image_view(view, None);
            }
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// The wavelet coefficients of a frame: per component and level, an array
/// view of its four bands (layers `4 * component ..`) and a view of its LL
/// band alone, which the next level's transform reads.
pub(crate) struct WaveletImages {
    high: Image,
    low: Image,
    pub bands: [[vk::ImageView; DECOMPOSITION_LEVELS]; NUM_COMPONENTS],
    pub ll: [[vk::ImageView; DECOMPOSITION_LEVELS]; NUM_COMPONENTS],
}

impl WaveletImages {
    pub fn new(context: &VideoContext, layout: &Layout) -> Result<Self> {
        // Copies are for the device tests, which read the coefficients back.
        let usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_SRC;
        let layers = (NUM_BANDS * NUM_COMPONENTS) as u32;
        let base = (layout.aligned_width / 2, layout.aligned_height / 2);
        let mut high = Image::new(
            context,
            vk::Format::R16_SFLOAT,
            base,
            FP16_LEVELS,
            layers,
            usage,
        )?;
        let mut low = Image::new(
            context,
            vk::Format::R32_SFLOAT,
            (base.0 >> FP16_LEVELS, base.1 >> FP16_LEVELS),
            DECOMPOSITION_LEVELS as u32 - FP16_LEVELS,
            layers,
            usage,
        )?;
        let mut bands = [[vk::ImageView::null(); DECOMPOSITION_LEVELS]; NUM_COMPONENTS];
        let mut ll = bands;
        for level in 0..DECOMPOSITION_LEVELS as u32 {
            let (image, format, mip) = if level < FP16_LEVELS {
                (&mut high, vk::Format::R16_SFLOAT, level)
            } else {
                (&mut low, vk::Format::R32_SFLOAT, level - FP16_LEVELS)
            };
            for component in 0..NUM_COMPONENTS {
                let base_layer = (NUM_BANDS * component) as u32;
                bands[component][level as usize] = image.view(
                    format,
                    vk::ImageViewType::TYPE_2D_ARRAY,
                    mip,
                    base_layer,
                    NUM_BANDS as u32,
                )?;
                ll[component][level as usize] =
                    image.view(format, vk::ImageViewType::TYPE_2D, mip, base_layer, 1)?;
            }
        }
        Ok(Self {
            high,
            low,
            bands,
            ll,
        })
    }

    /// Read one band back, for the device tests. Waits for the GPU.
    #[cfg(test)]
    pub fn read_band(
        &self,
        context: &VideoContext,
        layout: &Layout,
        component: usize,
        level: usize,
        band: usize,
    ) -> Result<Vec<f32>> {
        let (w, h) = layout.band_size(level);
        let fp16 = (level as u32) < FP16_LEVELS;
        let (image, mip) = if fp16 {
            (&self.high, level as u32)
        } else {
            (&self.low, level as u32 - FP16_LEVELS)
        };
        let texel = if fp16 { 2 } else { 4 };
        let buffer = Buffer::new(
            context,
            u64::from(w * h * texel),
            vk::BufferUsageFlags::TRANSFER_DST,
            Memory::Readback,
        )?;
        let mut commands = Commands::new(context)?;
        commands.begin()?;
        commands.barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        );
        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: mip,
                base_array_layer: (NUM_BANDS * component + band) as u32,
                layer_count: 1,
            },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            },
        };
        unsafe {
            context.device().cmd_copy_image_to_buffer(
                commands.cmd,
                image.image,
                vk::ImageLayout::GENERAL,
                buffer.buffer,
                &[region],
            )
        };
        commands.barrier(
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        commands.submit(&[])?;
        commands.wait()?;
        let bytes = buffer.read()?;
        Ok(if fp16 {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half_to_f32(u16::from_le_bytes(*b)))
                .collect()
        } else {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        })
    }

    /// Barriers that discard the coefficients and make the images writable
    /// by compute shaders, in `GENERAL` layout.
    pub fn discard_barriers(&self) -> [vk::ImageMemoryBarrier2<'static>; 2] {
        [self.high.image, self.low.image].map(|image| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::empty())
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_SAMPLED_READ,
                )
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: vk::REMAINING_MIP_LEVELS,
                    base_array_layer: 0,
                    layer_count: vk::REMAINING_ARRAY_LAYERS,
                })
        })
    }
}

/// The two samplers the transforms read with: mirrored for the wavelet's
/// edges, and transparent black past the edge for the quantizer.
pub(crate) struct Samplers {
    context: VideoContext,
    pub mirror: vk::Sampler,
    pub border: vk::Sampler,
}

impl Samplers {
    pub fn new(context: &VideoContext) -> Result<Self> {
        let create = |mode, border| {
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(mode)
                .address_mode_v(mode)
                .address_mode_w(mode)
                .border_color(border)
                .max_lod(0.0);
            unsafe { context.device().create_sampler(&info, None) }
                .map_err(PixelForgeError::vk("vkCreateSampler"))
        };
        let mirror = create(
            vk::SamplerAddressMode::MIRRORED_REPEAT,
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        )?;
        let border = match create(
            vk::SamplerAddressMode::CLAMP_TO_BORDER,
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        ) {
            Ok(sampler) => sampler,
            Err(e) => {
                unsafe { context.device().destroy_sampler(mirror, None) };
                return Err(e);
            }
        };
        Ok(Self {
            context: context.clone(),
            mirror,
            border,
        })
    }
}

impl Drop for Samplers {
    fn drop(&mut self) {
        unsafe {
            self.context.device().destroy_sampler(self.mirror, None);
            self.context.device().destroy_sampler(self.border, None);
        }
    }
}

/// A descriptor for a kernel's binding, in binding order.
#[derive(Clone, Copy)]
pub(crate) enum Binding {
    /// A combined image sampler in `GENERAL` or the given layout.
    Sampled(vk::ImageView, vk::Sampler, vk::ImageLayout),
    /// A storage image in `GENERAL`.
    Storage(vk::ImageView),
    /// A whole storage buffer.
    Buffer(vk::Buffer),
}

impl Binding {
    fn descriptor_type(&self) -> vk::DescriptorType {
        match self {
            Self::Sampled(..) => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            Self::Storage(_) => vk::DescriptorType::STORAGE_IMAGE,
            Self::Buffer(_) => vk::DescriptorType::STORAGE_BUFFER,
        }
    }
}

/// How to create a compute kernel.
pub(crate) struct KernelInfo<'a> {
    pub name: &'static str,
    pub spirv: &'static [u8],
    pub bindings: &'a [vk::DescriptorType],
    pub push_size: u32,
    /// Specialization constants by id, as their 4 bytes (`VkBool32`, float
    /// or uint).
    pub specialization: &'a [(u32, u32)],
    pub subgroup: Option<SubgroupConfig>,
}

/// A compute pipeline whose descriptors are pushed with each dispatch.
pub(crate) struct Kernel {
    context: VideoContext,
    set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
    push_size: u32,
}

impl Kernel {
    pub fn new(context: &VideoContext, info: &KernelInfo) -> Result<Self> {
        let device = context.device();
        let bindings: Vec<_> = info
            .bindings
            .iter()
            .enumerate()
            .map(|(i, &ty)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        let set_layout = unsafe { device.create_descriptor_set_layout(&set_info, None) }
            .map_err(PixelForgeError::vk("vkCreateDescriptorSetLayout"))?;

        let mut this = Self {
            context: context.clone(),
            set_layout,
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            push_size: info.push_size,
        };

        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(info.push_size)];
        let mut layout_info =
            vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&set_layout));
        if info.push_size > 0 {
            layout_info = layout_info.push_constant_ranges(&ranges);
        }
        this.layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
            .map_err(PixelForgeError::vk("vkCreatePipelineLayout"))?;

        let code: Vec<u32> = info
            .spirv
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        let module = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
        }
        .map_err(PixelForgeError::vk("vkCreateShaderModule"))?;

        let entries: Vec<_> = info
            .specialization
            .iter()
            .enumerate()
            .map(|(i, &(id, _))| vk::SpecializationMapEntry {
                constant_id: id,
                offset: 4 * i as u32,
                size: 4,
            })
            .collect();
        let data: Vec<u8> = info
            .specialization
            .iter()
            .flat_map(|&(_, value)| value.to_le_bytes())
            .collect();
        let specialization = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&data);

        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&specialization);
        if let Some(subgroup) = info.subgroup {
            stage = stage.flags(subgroup.flags);
            if let Some(size) = subgroup.required_size {
                required = required.required_subgroup_size(size);
                stage = stage.push(&mut required);
            }
        }
        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(this.layout);
        let result = unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
        };
        unsafe { device.destroy_shader_module(module, None) };
        this.pipeline =
            result.map_err(|(_, e)| PixelForgeError::vulkan("vkCreateComputePipelines", e))?[0];
        tracing::trace!("PyroWave kernel {} created", info.name);
        Ok(this)
    }

    /// Bind the kernel, its descriptors and push constants into `cmd`.
    pub fn bind(&self, commands: &Commands, bindings: &[Binding], push: &[u8]) {
        let device = self.context.device();
        let cmd = commands.cmd;
        debug_assert_eq!(push.len(), self.push_size as usize);
        let images: Vec<[vk::DescriptorImageInfo; 1]> = bindings
            .iter()
            .map(|binding| match *binding {
                Binding::Sampled(view, sampler, layout) => [vk::DescriptorImageInfo {
                    sampler,
                    image_view: view,
                    image_layout: layout,
                }],
                Binding::Storage(view) => [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: view,
                    image_layout: vk::ImageLayout::GENERAL,
                }],
                Binding::Buffer(_) => [vk::DescriptorImageInfo::default()],
            })
            .collect();
        let buffers: Vec<[vk::DescriptorBufferInfo; 1]> = bindings
            .iter()
            .map(|binding| match *binding {
                Binding::Buffer(buffer) => [vk::DescriptorBufferInfo {
                    buffer,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                }],
                _ => [vk::DescriptorBufferInfo::default()],
            })
            .collect();
        let writes: Vec<_> = bindings
            .iter()
            .enumerate()
            .map(|(i, binding)| {
                let write = vk::WriteDescriptorSet::default()
                    .dst_binding(i as u32)
                    .descriptor_type(binding.descriptor_type());
                match binding {
                    Binding::Buffer(_) => write.buffer_info(&buffers[i]),
                    _ => write.image_info(&images[i]),
                }
            })
            .collect();
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            commands.push_descriptor.cmd_push_descriptor_set(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &writes,
            );
            if !push.is_empty() {
                device.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
        }
    }

    /// Bind and dispatch `groups` workgroups.
    pub fn dispatch(
        &self,
        commands: &Commands,
        bindings: &[Binding],
        push: &[u8],
        groups: (u32, u32),
    ) {
        self.bind(commands, bindings, push);
        unsafe {
            self.context
                .device()
                .cmd_dispatch(commands.cmd, groups.0, groups.1, 1)
        };
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        let device = self.context.device();
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// Push constants as bytes: every field the shaders take is 4 bytes.
pub(crate) fn push_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A command buffer on the compute queue and the fence of its last
/// submission. One frame is recorded and submitted at a time.
pub(crate) struct Commands {
    context: VideoContext,
    pool: vk::CommandPool,
    pub cmd: vk::CommandBuffer,
    fence: vk::Fence,
    in_flight: bool,
    /// Signalled by each submission, for the points handed out.
    timeline: TimelineChain,
    push_descriptor: ash::khr::push_descriptor::Device,
}

/// Waits on `points`, holding back every stage.
pub(crate) fn wait_infos(
    points: impl IntoIterator<Item = TimelinePoint>,
) -> Vec<vk::SemaphoreSubmitInfo<'static>> {
    points.into_iter().map(|p| p.wait_info()).collect()
}

impl Commands {
    pub fn new(context: &VideoContext) -> Result<Self> {
        let device = context.device();
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(context.compute_queue_family())
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(PixelForgeError::vk("vkCreateCommandPool"))?;
        let mut this = Self {
            context: context.clone(),
            pool,
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            in_flight: false,
            timeline: TimelineChain::new(context)?,
            push_descriptor: ash::khr::push_descriptor::Device::load(context.instance(), device),
        };
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        this.cmd = unsafe { device.allocate_command_buffers(&alloc) }
            .map_err(PixelForgeError::vk("vkAllocateCommandBuffers"))?[0];
        this.fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(PixelForgeError::vk("vkCreateFence"))?;
        Ok(this)
    }

    /// Wait for the last submission, then start recording a new one.
    pub fn begin(&mut self) -> Result<()> {
        self.wait()?;
        let device = self.context.device();
        unsafe {
            device
                .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .map_err(PixelForgeError::vk("vkResetCommandBuffer"))?;
            device
                .begin_command_buffer(
                    self.cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(PixelForgeError::vk("vkBeginCommandBuffer"))
        }
    }

    /// End recording and submit to the compute queue after `waits`. Returns
    /// the point the submission signals once it is done.
    pub fn submit(&mut self, waits: &[vk::SemaphoreSubmitInfo<'static>]) -> Result<TimelinePoint> {
        self.submit_with(waits, &[])
    }

    /// As [`Self::submit`], also signalling `signals`.
    pub fn submit_with(
        &mut self,
        waits: &[vk::SemaphoreSubmitInfo<'static>],
        signals: &[vk::SemaphoreSubmitInfo<'static>],
    ) -> Result<TimelinePoint> {
        let device = self.context.device();
        unsafe { device.end_command_buffer(self.cmd) }
            .map_err(PixelForgeError::vk("vkEndCommandBuffer"))?;
        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd)];
        let (semaphore, value) = self.timeline.pending_signal();
        let mut all_signals = vec![
            vk::SemaphoreSubmitInfo::default()
                .semaphore(semaphore)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        ];
        all_signals.extend_from_slice(signals);
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(&cmds)
            .wait_semaphore_infos(waits)
            .signal_semaphore_infos(&all_signals);
        unsafe { device.reset_fences(&[self.fence]) }
            .map_err(PixelForgeError::vk("vkResetFences"))?;
        unsafe {
            self.context
                .submit2(self.context.compute_queue(), &[submit], self.fence)
        }
        .map_err(PixelForgeError::vk("vkQueueSubmit2"))?;
        self.timeline.commit();
        self.in_flight = true;
        Ok(TimelinePoint::new(semaphore, value))
    }

    /// Wait for the last submission to finish.
    pub fn wait(&mut self) -> Result<()> {
        if self.in_flight {
            unsafe {
                self.context
                    .device()
                    .wait_for_fences(&[self.fence], true, u64::MAX)
            }
            .map_err(PixelForgeError::vk("vkWaitForFences"))?;
            self.in_flight = false;
        }
        Ok(())
    }

    /// A global memory barrier.
    pub fn barrier(
        &self,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)];
        self.dependency(&vk::DependencyInfo::default().memory_barriers(&barrier));
    }

    /// Compute writes, then compute reads and writes.
    pub fn compute_barrier(&self) {
        self.barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_SAMPLED_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
    }

    pub fn image_barriers(&self, barriers: &[vk::ImageMemoryBarrier2]) {
        self.dependency(&vk::DependencyInfo::default().image_memory_barriers(barriers));
    }

    fn dependency(&self, info: &vk::DependencyInfo) {
        unsafe { self.context.sync2().cmd_pipeline_barrier2(self.cmd, info) };
    }

    /// Fill `size` bytes of `buffer` from offset 0 with zeroes.
    pub fn zero(&self, buffer: vk::Buffer, size: u64) {
        unsafe {
            self.context
                .device()
                .cmd_fill_buffer(self.cmd, buffer, 0, size, 0)
        };
    }
}

impl Drop for Commands {
    fn drop(&mut self) {
        let _ = self.wait();
        let device = self.context.device();
        unsafe {
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.pool, None);
            // Not destroyed here: a caller may still wait on a point handed out.
            self.context.retire_semaphore(self.timeline.semaphore());
        }
    }
}

/// An IEEE half to a float.
#[cfg(test)]
pub(crate) fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((h >> 10) & 0x1f);
    let mantissa = f32::from(h & 0x3ff);
    sign * match exponent {
        0 => mantissa * (-24f32).exp2(),
        31 => f32::INFINITY,
        e => (1.0 + mantissa / 1024.0) * ((e - 15) as f32).exp2(),
    }
}
