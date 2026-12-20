//! The references an encoder holds in its DPB, and the rules for which ones
//! it keeps: the same for each codec.
//!
//! The window counts the IDR and P-frames (level 0). The B-frames of a
//! pyramid that are references are held on top of it, until a later
//! reference frame of their level or of a level above makes them of no more
//! use (see [`obsolete_b_references`]).
//!
//! With acknowledgements ([`Acknowledgements`]), two more references can be
//! held outside the window: the candidate, a frame the client is asked to
//! acknowledge, and the anchor, the newest frame the client acknowledged.
//! The window does not count them and does not drop them, so the anchor is
//! still there when a loss covers the whole window.

use super::gop::obsolete_b_references;

/// One reference frame in the DPB.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reference<T> {
    pub dpb_slot: u8,
    /// The POC: twice the frames shown since the last IDR.
    pub poc: i32,
    /// Display order (`pts`) since the encoder was made.
    pub display_order: u64,
    /// Encode order since the encoder was made.
    pub encode_index: u64,
    /// 0 for an IDR or P-frame, and the pyramid level of a B-frame.
    pub level: u8,
    /// What only one codec needs to know about the reference.
    pub codec: T,
}

/// The DPB slots that acknowledgements take on top of the window: the
/// candidate and the anchor.
pub(crate) const ACKNOWLEDGED_SLOTS: usize = 2;

/// How long the references held for acknowledgements may stay, in frames
/// encoded since them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Acknowledgements {
    /// A candidate with no acknowledgement after this many frames is let go,
    /// and the next reference frame becomes the candidate.
    pub candidate_timeout: u64,
    /// The anchor is let go after this many frames: the codec's counters
    /// can no longer tell it apart from a newer frame.
    pub max_age: u64,
}

impl Acknowledgements {
    /// The limits for a stream of `frame_rate` frames a second, in a codec
    /// that can refer back at most `max_age` frames.
    pub fn new(frame_rate: f64, max_age: u64) -> Self {
        // Half a second: an acknowledgement takes a round trip.
        let half_second = (frame_rate / 2.0).ceil() as u64;
        Self {
            candidate_timeout: half_second.clamp(8, (max_age / 2).max(1)),
            max_age,
        }
    }
}

/// The references held, newest first in encode order.
pub(crate) struct ReferenceSet<T> {
    references: Vec<Reference<T>>,
    /// How many IDR and P-frames stay, other than the candidate and the
    /// anchor.
    window: usize,
    /// `None` when no frame is held for acknowledgements.
    acknowledgements: Option<Acknowledgements>,
    /// The encode index of the frame the client is asked to acknowledge.
    candidate: Option<u64>,
    /// The encode index of the newest frame the client acknowledged.
    anchor: Option<u64>,
}

impl<T: Copy> ReferenceSet<T> {
    pub fn new(window: u32) -> Self {
        Self {
            references: Vec::new(),
            window: window.max(1) as usize,
            acknowledgements: None,
            candidate: None,
            anchor: None,
        }
    }

    /// Hold a candidate and an anchor on top of the window, see
    /// [`Acknowledgements`].
    pub fn with_acknowledgements(mut self, acknowledgements: Option<Acknowledgements>) -> Self {
        self.acknowledgements = acknowledgements;
        self
    }

    /// Whether a candidate and an anchor are held on top of the window.
    pub fn holds_acknowledged(&self) -> bool {
        self.acknowledgements.is_some()
    }

    /// The references, newest first in encode order.
    pub fn as_slice(&self) -> &[Reference<T>] {
        &self.references
    }

    pub fn is_empty(&self) -> bool {
        self.references.is_empty()
    }

    pub fn len(&self) -> usize {
        self.references.len()
    }

    /// The newest `count` references, in encode order.
    pub fn newest(&self, count: usize) -> &[Reference<T>] {
        &self.references[..self.references.len().min(count)]
    }

    /// Drop all references, for an IDR.
    pub fn clear(&mut self) {
        self.references.clear();
        self.candidate = None;
        self.anchor = None;
    }

    /// Whether `reference` is the candidate or the anchor.
    fn is_pinned(&self, reference: &Reference<T>) -> bool {
        Some(reference.encode_index) == self.candidate
            || Some(reference.encode_index) == self.anchor
    }

    /// The IDR and P-frames the window counts, oldest last.
    fn in_window(&self) -> impl DoubleEndedIterator<Item = &Reference<T>> {
        self.references
            .iter()
            .filter(|r| r.level == 0 && !self.is_pinned(r))
    }

    /// Before a reference frame of `level` is encoded: drop the B-frame
    /// references it makes of no more use, and return them.
    pub fn drop_obsolete(&mut self, level: u8) -> Vec<Reference<T>> {
        let levels: Vec<u8> = self.references.iter().map(|r| r.level).collect();
        obsolete_b_references(&levels, level)
            .into_iter()
            .rev()
            .map(|index| self.references.remove(index))
            .collect()
    }

    /// The reference that [`Self::insert`] drops for a new reference frame
    /// of `level`, if any: the oldest IDR or P-frame in the window, once the
    /// window is full. None for a frame that becomes the candidate, which
    /// the window does not count.
    pub fn window_victim(&self, level: u8) -> Option<&Reference<T>> {
        if level > 0 || self.takes_candidate(level, false) || self.in_window().count() < self.window
        {
            return None;
        }
        self.in_window().next_back()
    }

    /// Whether the reference frame of `level` encoded next becomes the
    /// candidate: there is none, and it is a P-frame. An IDR is not one, and
    /// the P-frame after it is.
    pub fn takes_candidate(&self, level: u8, is_idr: bool) -> bool {
        self.acknowledgements.is_some() && level == 0 && !is_idr && self.candidate.is_none()
    }

    /// Add the frame just encoded as the newest reference, and drop the
    /// oldest IDR or P-frame in the window if that makes the window too
    /// full. The frame becomes the candidate if [`Self::takes_candidate`]
    /// says so.
    pub fn insert(&mut self, reference: Reference<T>, is_idr: bool) {
        let candidate = self.takes_candidate(reference.level, is_idr);
        let victim = self
            .window_victim(reference.level)
            .filter(|_| !is_idr)
            .map(|victim| victim.encode_index);
        self.references.retain(|r| Some(r.encode_index) != victim);
        self.references.insert(0, reference);
        if candidate {
            self.candidate = Some(reference.encode_index);
        }
    }

    /// Before the frame with `encode_index` is encoded: drop a candidate
    /// that has waited too long for its acknowledgement, and an anchor that
    /// is too old to refer to. Returns them.
    ///
    /// They are dropped, and do not go back to the window, for the reason
    /// [`Self::acknowledge`] gives.
    pub fn expire(&mut self, encode_index: u64) -> Vec<Reference<T>> {
        let Some(limits) = self.acknowledgements else {
            return Vec::new();
        };
        let age = |held: u64| encode_index.saturating_sub(held);
        let mut expired = Vec::new();
        if let Some(candidate) = self
            .candidate
            .filter(|&c| age(c) > limits.candidate_timeout)
        {
            self.candidate = None;
            expired.push(candidate);
        }
        if let Some(anchor) = self.anchor.filter(|&a| age(a) > limits.max_age) {
            self.anchor = None;
            expired.push(anchor);
        }
        let mut dropped = Vec::new();
        self.references.retain(|r| {
            let gone = expired.contains(&r.encode_index);
            if gone {
                dropped.push(*r);
            }
            !gone
        });
        dropped
    }

    /// The anchor: the newest frame the client acknowledged.
    pub fn anchor(&self) -> Option<&Reference<T>> {
        let anchor = self.anchor?;
        self.references.iter().find(|r| r.encode_index == anchor)
    }

    /// The client decoded the frame shown at `display_order`. If that is
    /// the candidate, it becomes the anchor, and the anchor before it is
    /// dropped. Returns that one.
    ///
    /// The anchor before is dropped, and does not go back to the window,
    /// because a codec can hold the candidate and the anchor in another way
    /// than the window (H.264 as long-term references). It is older than the
    /// new anchor, so it would have been the next to go anyway.
    pub fn acknowledge(&mut self, display_order: u64) -> Option<Reference<T>> {
        let acknowledged = self.candidate.filter(|&c| {
            self.references
                .iter()
                .any(|r| r.encode_index == c && r.display_order == display_order)
        })?;
        let before = self.anchor.replace(acknowledged);
        self.candidate = None;
        let index = self
            .references
            .iter()
            .position(|r| Some(r.encode_index) == before)?;
        Some(self.references.remove(index))
    }

    /// A DPB slot that no reference holds, out of `slot_count`: `preferred`
    /// if that one is free, or else the lowest free one.
    pub fn free_slot(&self, slot_count: usize, preferred: Option<u8>) -> u8 {
        let free = |slot: &u8| !self.references.iter().any(|r| r.dpb_slot == *slot);
        preferred
            .filter(|slot| (*slot as usize) < slot_count && free(slot))
            .or_else(|| (0..slot_count as u8).find(free))
            .expect("the DPB has a slot for the frame being encoded")
    }

    /// The references shown before the frame with POC `poc`, and those
    /// shown after it, each nearest first.
    pub fn around(&self, poc: i32) -> (Vec<Reference<T>>, Vec<Reference<T>>) {
        let mut before: Vec<Reference<T>> = self
            .references
            .iter()
            .filter(|r| r.poc < poc)
            .copied()
            .collect();
        let mut after: Vec<Reference<T>> = self
            .references
            .iter()
            .filter(|r| r.poc > poc)
            .copied()
            .collect();
        before.sort_by_key(|r| std::cmp::Reverse(r.poc));
        after.sort_by_key(|r| r.poc);
        (before, after)
    }

    /// Reference frame invalidation: drop the references a client that lost
    /// the frame shown at `first_lost_display_order`, and every frame after
    /// it, cannot decode. Returns them.
    ///
    /// A client loses packets in decode order. So what it lost begins with
    /// the first frame encoded that is shown at or after the lost one, and
    /// every reference encoded from there on is lost too. Without B-frames
    /// that is the references shown at or after the lost frame. With
    /// B-frames it can include a B-frame shown before it, which is the safe
    /// side.
    ///
    /// A frame shown at or after the lost one that is not a reference was
    /// encoded after a reference that is (the one after its group), and
    /// that reference is held: the window keeps every P-frame encoded since.
    pub fn invalidate(&mut self, first_lost_display_order: u64) -> Vec<Reference<T>> {
        let Some(first_lost) = self
            .references
            .iter()
            .filter(|r| r.display_order >= first_lost_display_order)
            .map(|r| r.encode_index)
            .min()
        else {
            return Vec::new();
        };
        let (lost, kept) = self
            .references
            .drain(..)
            .partition(|r| r.encode_index >= first_lost);
        self.references = kept;
        // The anchor survives when it was encoded before the loss, and then
        // it is what the next frame can recover from.
        self.candidate = self.candidate.filter(|&c| c < first_lost);
        self.anchor = self.anchor.filter(|&a| a < first_lost);
        lost
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(encode_index: u64, display_order: u64, level: u8) -> Reference<()> {
        Reference {
            dpb_slot: encode_index as u8,
            poc: 2 * display_order as i32,
            display_order,
            encode_index,
            level,
            codec: (),
        }
    }

    fn shown(set: &ReferenceSet<()>) -> Vec<u64> {
        set.as_slice().iter().map(|r| r.display_order).collect()
    }

    #[test]
    fn the_window_counts_p_frames_only() {
        let mut set = ReferenceSet::new(2);
        set.insert(reference(0, 0, 0), false);
        set.insert(reference(1, 4, 0), false);
        set.insert(reference(2, 2, 1), false);
        assert_eq!(shown(&set), [2, 4, 0]);
        assert!(set.window_victim(1).is_none());
        assert_eq!(set.window_victim(0).unwrap().display_order, 0);

        assert_eq!(set.drop_obsolete(0).len(), 1);
        set.insert(reference(5, 8, 0), false);
        assert_eq!(shown(&set), [8, 4]);
    }

    #[test]
    fn free_slot_prefers_the_slot_asked_for() {
        let mut set = ReferenceSet::new(4);
        set.insert(reference(0, 0, 0), false);
        set.insert(reference(2, 1, 0), false);
        assert_eq!(set.free_slot(4, None), 1);
        assert_eq!(set.free_slot(4, Some(3)), 3);
        assert_eq!(set.free_slot(4, Some(2)), 1);
    }

    #[test]
    fn around_sorts_nearest_first() {
        let mut set = ReferenceSet::new(4);
        for (e, d) in [(0, 0), (1, 8), (2, 4)] {
            set.insert(reference(e, d, 0), false);
        }
        let (before, after) = set.around(2 * 5);
        let d = |list: Vec<Reference<()>>| list.iter().map(|r| r.display_order).collect::<Vec<_>>();
        assert_eq!(d(before), [4, 0]);
        assert_eq!(d(after), [8]);
    }

    #[test]
    fn invalidation_without_b_frames_drops_what_is_shown_from_the_loss() {
        let mut set = ReferenceSet::new(4);
        for i in 0..4 {
            set.insert(reference(i, i, 0), false);
        }
        let lost: Vec<u64> = set.invalidate(2).iter().map(|r| r.display_order).collect();
        assert_eq!(lost, [3, 2]);
        assert_eq!(shown(&set), [1, 0]);
        assert!(set.invalidate(7).is_empty());
    }

    #[test]
    fn invalidation_with_b_frames_drops_what_is_encoded_from_the_loss() {
        // I0 P4 B2 b1 b3, then b3 is lost: P4 is the first frame encoded
        // that is shown at or after it, so P4 and B2 go, and I0 stays.
        let mut set = ReferenceSet::new(2);
        set.insert(reference(0, 0, 0), false);
        set.insert(reference(1, 4, 0), false);
        set.insert(reference(2, 2, 1), false);
        set.invalidate(3);
        assert_eq!(shown(&set), [0]);
    }

    fn acknowledged(window: u32) -> ReferenceSet<()> {
        ReferenceSet::new(window).with_acknowledgements(Some(Acknowledgements {
            candidate_timeout: 10,
            max_age: 40,
        }))
    }

    #[test]
    fn the_window_does_not_drop_the_candidate_or_the_anchor() {
        let mut set = acknowledged(2);
        set.insert(reference(0, 0, 0), false);
        assert!(!set.takes_candidate(0, false));
        set.insert(reference(1, 1, 0), false);
        set.insert(reference(2, 2, 0), false);
        set.insert(reference(3, 3, 0), false);
        // Frame 0 is the candidate, and the window holds 2 and 3.
        assert_eq!(shown(&set), [3, 2, 0]);

        assert!(set.acknowledge(0).is_none());
        assert!(set.takes_candidate(0, false));
        set.insert(reference(4, 4, 0), false);
        set.insert(reference(5, 5, 0), false);
        set.insert(reference(6, 6, 0), false);
        // 0 is the anchor, 4 the candidate, and the window holds 5 and 6.
        assert_eq!(shown(&set), [6, 5, 4, 0]);

        // Acknowledging 4 drops 0.
        assert_eq!(set.acknowledge(4).unwrap().display_order, 0);
        assert_eq!(set.anchor().unwrap().display_order, 4);
        assert_eq!(shown(&set), [6, 5, 4]);
    }

    #[test]
    fn only_the_candidate_is_acknowledged() {
        let mut set = acknowledged(2);
        set.insert(reference(0, 0, 0), false);
        set.insert(reference(1, 1, 0), false);
        assert!(set.acknowledge(1).is_none());
        assert!(set.anchor().is_none());
        assert!(!set.takes_candidate(0, false));
        set.acknowledge(0);
        assert_eq!(set.anchor().unwrap().display_order, 0);
        assert!(set.takes_candidate(0, false));
        // An acknowledgement that comes again changes nothing.
        assert!(set.acknowledge(0).is_none());
        assert!(set.takes_candidate(0, false));
    }

    #[test]
    fn the_anchor_survives_a_loss_of_the_whole_window() {
        let mut set = acknowledged(2);
        for i in 0..6 {
            set.insert(reference(i, i, 0), false);
            if i == 1 {
                set.acknowledge(0);
            }
        }
        // 0 is the anchor, and 2, the frame after its acknowledgement, the
        // candidate.
        assert_eq!(shown(&set), [5, 4, 2, 0]);
        let lost: Vec<u64> = set.invalidate(1).iter().map(|r| r.display_order).collect();
        assert_eq!(lost, [5, 4, 2]);
        assert_eq!(shown(&set), [0]);
        // The candidate was lost, so the next frame becomes one.
        assert!(set.takes_candidate(0, false));
        // Recovering from the anchor keeps it: the window fills again.
        for i in 6..9 {
            set.insert(reference(i, i, 0), false);
        }
        assert_eq!(shown(&set), [8, 7, 6, 0]);
    }

    #[test]
    fn a_loss_before_the_anchor_drops_it() {
        let mut set = acknowledged(2);
        set.insert(reference(0, 0, 0), false);
        set.acknowledge(0);
        set.insert(reference(1, 1, 0), false);
        set.invalidate(0);
        assert!(set.is_empty());
    }

    #[test]
    fn a_candidate_with_no_acknowledgement_expires() {
        let mut set = acknowledged(2);
        set.insert(reference(0, 0, 0), false);
        for i in 1..=10 {
            assert!(set.expire(i).is_empty());
            set.insert(reference(i, i, 0), false);
        }
        // At frame 11 the candidate, 0, has waited longer than 10 frames.
        let dropped: Vec<u64> = set.expire(11).iter().map(|r| r.display_order).collect();
        assert_eq!(dropped, [0]);
        assert!(set.takes_candidate(0, false));
        // Its acknowledgement now comes too late.
        assert!(set.acknowledge(0).is_none());
        assert!(set.anchor().is_none());
    }

    #[test]
    fn an_old_anchor_expires() {
        let mut set = acknowledged(2);
        set.insert(reference(0, 0, 0), false);
        set.acknowledge(0);
        for i in 1..=40 {
            set.expire(i);
            set.insert(reference(i, i, 0), false);
            // Every candidate is lost, so the anchor stays 0.
        }
        assert!(set.as_slice().iter().any(|r| r.display_order == 0));
        let dropped: Vec<u64> = set.expire(41).iter().map(|r| r.display_order).collect();
        assert_eq!(dropped, [0]);
    }

    #[test]
    fn an_idr_is_not_the_candidate() {
        let mut set = acknowledged(2);
        assert!(!set.takes_candidate(0, true));
        set.insert(reference(0, 0, 0), true);
        assert!(set.takes_candidate(0, false));
        set.insert(reference(1, 1, 0), false);
        assert!(!set.takes_candidate(0, false));
        // An IDR clears the pins.
        set.clear();
        assert!(set.takes_candidate(0, false));
    }

    #[test]
    fn the_candidate_takes_no_place_in_the_window() {
        let mut set = acknowledged(2);
        set.insert(reference(0, 0, 0), true);
        set.insert(reference(1, 1, 0), false);
        set.insert(reference(2, 2, 0), false);
        // 1 is the candidate: the window holds 0 and 2, and is full.
        assert_eq!(set.window_victim(0).unwrap().display_order, 0);
        set.acknowledge(1);
        // The next frame becomes the candidate, so it drops nothing.
        assert!(set.window_victim(0).is_none());
        set.insert(reference(3, 3, 0), false);
        assert_eq!(shown(&set), [3, 2, 1, 0]);
    }

    #[test]
    fn without_acknowledgements_nothing_is_pinned() {
        let mut set = ReferenceSet::new(2);
        for i in 0..4 {
            set.insert(reference(i, i, 0), false);
        }
        assert!(!set.takes_candidate(0, true));
        assert!(set.acknowledge(2).is_none());
        assert!(set.expire(100).is_empty());
        assert_eq!(shown(&set), [3, 2]);
    }
}
