//! What a device needs for PyroWave, and turning it on.

use std::ffi::CStr;

use ash::vk;
use ash::vk::TaggedStructure;

/// The subgroup operations the shaders use.
const SUBGROUP_OPERATIONS: vk::SubgroupFeatureFlags = vk::SubgroupFeatureFlags::from_raw(
    vk::SubgroupFeatureFlags::BASIC.as_raw()
        | vk::SubgroupFeatureFlags::VOTE.as_raw()
        | vk::SubgroupFeatureFlags::ARITHMETIC.as_raw()
        | vk::SubgroupFeatureFlags::BALLOT.as_raw()
        | vk::SubgroupFeatureFlags::SHUFFLE.as_raw()
        | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE.as_raw()
        | vk::SubgroupFeatureFlags::CLUSTERED.as_raw(),
);

/// The device extensions PyroWave needs, besides `VK_KHR_push_descriptor`,
/// which pixelforge enables wherever the device has it. 16-bit storage is
/// core in Vulkan 1.1, so it is a feature only.
pub(crate) const EXTENSIONS: [&CStr; 3] = [
    ash::khr::shader_float16_int8::NAME,
    ash::khr::_8bit_storage::NAME,
    ash::ext::subgroup_size_control::NAME,
];

/// What a device that runs PyroWave reports about its subgroups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PyroWaveSupport {
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    /// Whether a compute pipeline can ask for one subgroup size.
    pub required_size_compute: bool,
}

/// How a pipeline is to be created for the subgroup sizes it works with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SubgroupConfig {
    pub flags: vk::PipelineShaderStageCreateFlags,
    /// A size to ask for, when the device's whole range does not fit.
    pub required_size: Option<u32>,
}

impl PyroWaveSupport {
    /// The pipeline flags for a shader that works with full subgroups of
    /// `2^min_log2` to `2^max_log2` invocations, or `None` if the device can
    /// give it none of those sizes. Mirrors Granite's subgroup size control,
    /// which upstream relies on.
    pub fn subgroup_config(&self, min_log2: u32, max_log2: u32) -> Option<SubgroupConfig> {
        let (min, max) = (1 << min_log2, 1 << max_log2);
        let full = vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS_EXT;
        if self.min_subgroup_size >= min && self.max_subgroup_size <= max {
            return Some(SubgroupConfig {
                flags: full | vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE_EXT,
                required_size: None,
            });
        }
        if !self.required_size_compute {
            return None;
        }
        // The largest size both the device and the shader can do.
        let size = self.max_subgroup_size.min(max);
        (size >= min && size >= self.min_subgroup_size).then_some(SubgroupConfig {
            flags: full,
            required_size: Some(size),
        })
    }

    /// The subgroup size and its configuration for the rate control's
    /// resolve shader, which is written for one of 64, 16 or 32 lanes.
    pub fn resolve_subgroup(&self) -> Option<(u32, SubgroupConfig)> {
        [6, 4, 5]
            .into_iter()
            .find_map(|log2| Some((1 << log2, self.subgroup_config(log2, log2)?)))
    }
}

/// Whether `physical_device` can run PyroWave, and if so what it reports.
/// `has` says whether the device offers an extension.
pub(crate) fn query(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    has: impl Fn(&CStr) -> bool,
) -> std::result::Result<PyroWaveSupport, String> {
    for name in EXTENSIONS
        .into_iter()
        .chain([ash::khr::push_descriptor::NAME])
    {
        if !has(name) {
            return Err(format!("no {}", name.to_string_lossy()));
        }
    }

    let mut float16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut storage8 = vk::PhysicalDevice8BitStorageFeatures::default();
    let mut storage16 = vk::PhysicalDevice16BitStorageFeatures::default();
    let mut subgroup_size = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push(&mut float16)
        .push(&mut storage8)
        .push(&mut storage16)
        .push(&mut subgroup_size);
    unsafe { instance.get_physical_device_features2(physical_device, &mut features) };
    let core = features.features;

    let missing: Vec<&str> = [
        (float16.shader_float16, "shaderFloat16"),
        (core.shader_int16, "shaderInt16"),
        (
            storage8.storage_buffer8_bit_access,
            "storageBuffer8BitAccess",
        ),
        (
            storage16.storage_buffer16_bit_access,
            "storageBuffer16BitAccess",
        ),
        (subgroup_size.subgroup_size_control, "subgroupSizeControl"),
        (subgroup_size.compute_full_subgroups, "computeFullSubgroups"),
        (
            core.shader_storage_image_write_without_format,
            "shaderStorageImageWriteWithoutFormat",
        ),
    ]
    .into_iter()
    .filter(|(enabled, _)| *enabled == 0)
    .map(|(_, name)| name)
    .collect();
    if !missing.is_empty() {
        return Err(format!("missing features {}", missing.join(", ")));
    }

    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut size_control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default()
        .push(&mut subgroup)
        .push(&mut size_control);
    unsafe { instance.get_physical_device_properties2(physical_device, &mut properties) };
    if !subgroup
        .supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
        || !subgroup.supported_operations.contains(SUBGROUP_OPERATIONS)
    {
        return Err(format!(
            "subgroup operations {:?} in stages {:?}, needs {:?} in compute",
            subgroup.supported_operations, subgroup.supported_stages, SUBGROUP_OPERATIONS
        ));
    }

    for format in [vk::Format::R16_SFLOAT, vk::Format::R32_SFLOAT] {
        let props =
            unsafe { instance.get_physical_device_format_properties(physical_device, format) };
        let needed = vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE;
        if !props.optimal_tiling_features.contains(needed) {
            return Err(format!("{format:?} cannot be a sampled storage image"));
        }
    }

    let support = PyroWaveSupport {
        min_subgroup_size: size_control.min_subgroup_size,
        max_subgroup_size: size_control.max_subgroup_size,
        required_size_compute: size_control
            .required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::COMPUTE),
    };
    // Each shader's range, from upstream; the resolve shader's is checked
    // separately since it takes one size of several.
    for (min, max) in [(2, 7), (3, 7), (4, 6), (4, 7)] {
        if support.subgroup_config(min, max).is_none() {
            return Err(format!(
                "subgroups of {}..={} lanes cannot run shaders written for {}..={}",
                support.min_subgroup_size,
                support.max_subgroup_size,
                1 << min,
                1 << max
            ));
        }
    }
    if support.resolve_subgroup().is_none() {
        return Err("no subgroup size of 16, 32 or 64 lanes".to_string());
    }
    Ok(support)
}

/// The feature structs PyroWave turns on, to chain into `vkCreateDevice`.
pub(crate) struct EnabledFeatures {
    float16: vk::PhysicalDeviceShaderFloat16Int8Features<'static>,
    storage8: vk::PhysicalDevice8BitStorageFeatures<'static>,
    storage16: vk::PhysicalDevice16BitStorageFeatures<'static>,
    subgroup_size: vk::PhysicalDeviceSubgroupSizeControlFeatures<'static>,
}

impl EnabledFeatures {
    pub fn new() -> Self {
        Self {
            float16: vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true),
            storage8: vk::PhysicalDevice8BitStorageFeatures::default()
                .storage_buffer8_bit_access(true),
            storage16: vk::PhysicalDevice16BitStorageFeatures::default()
                .storage_buffer16_bit_access(true),
            subgroup_size: vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
                .subgroup_size_control(true)
                .compute_full_subgroups(true),
        }
    }

    /// The core features, to merge into `pEnabledFeatures`.
    pub fn core(features: vk::PhysicalDeviceFeatures) -> vk::PhysicalDeviceFeatures {
        vk::PhysicalDeviceFeatures {
            shader_int16: vk::TRUE,
            shader_storage_image_write_without_format: vk::TRUE,
            ..features
        }
    }

    /// Chain the extension feature structs into `info`.
    pub fn chain<'a>(&'a mut self, info: vk::DeviceCreateInfo<'a>) -> vk::DeviceCreateInfo<'a> {
        info.push(&mut self.float16)
            .push(&mut self.storage8)
            .push(&mut self.storage16)
            .push(&mut self.subgroup_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NVIDIA: PyroWaveSupport = PyroWaveSupport {
        min_subgroup_size: 32,
        max_subgroup_size: 32,
        required_size_compute: true,
    };
    const AMD: PyroWaveSupport = PyroWaveSupport {
        min_subgroup_size: 32,
        max_subgroup_size: 64,
        required_size_compute: true,
    };
    const INTEL: PyroWaveSupport = PyroWaveSupport {
        min_subgroup_size: 8,
        max_subgroup_size: 32,
        required_size_compute: true,
    };

    #[test]
    fn a_range_the_device_fits_in_varies() {
        let config = NVIDIA.subgroup_config(4, 6).unwrap();
        assert_eq!(config.required_size, None);
        assert!(
            config
                .flags
                .contains(vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE_EXT)
        );
        assert_eq!(AMD.subgroup_config(4, 6).unwrap().required_size, None);
    }

    #[test]
    fn otherwise_a_size_is_required() {
        // Intel goes down to 8, below the 16 the shader needs.
        assert_eq!(INTEL.subgroup_config(4, 6).unwrap().required_size, Some(32));
        assert_eq!(AMD.subgroup_config(5, 5).unwrap().required_size, Some(32));
        assert_eq!(NVIDIA.subgroup_config(6, 6), None);
        let no_required = PyroWaveSupport {
            required_size_compute: false,
            ..INTEL
        };
        assert_eq!(no_required.subgroup_config(4, 6), None);
    }

    #[test]
    fn the_resolve_shader_prefers_64_then_16_then_32() {
        assert_eq!(AMD.resolve_subgroup().unwrap().0, 64);
        assert_eq!(INTEL.resolve_subgroup().unwrap().0, 16);
        assert_eq!(NVIDIA.resolve_subgroup().unwrap().0, 32);
    }
}
