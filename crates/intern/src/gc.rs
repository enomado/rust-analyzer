//! Garbage collection of interned values.
//!
//! The GC is a simple mark-and-sweep GC: you first mark all storages, then the
//! GC visits them, and each live value they refer, recursively, then removes
//! those not marked. The sweep phase is done in parallel.

use std::{
    hash::{BuildHasher, Hash},
    marker::PhantomData,
    ops::ControlFlow,
};

use dashmap::{DashMap, SharedValue};
use hashbrown::raw::RawTable;
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use rustc_hash::{FxBuildHasher, FxHashSet};
use triomphe::{Arc, ThinArc};

use crate::{Internable, InternedRef, InternedSliceRef, SliceInternable};

trait Storage {
    fn len(&self) -> usize;

    fn mark(&self, gc: &mut GarbageCollector);

    fn sweep(&self, gc: &GarbageCollector);
}

struct InternedStorage<T>(PhantomData<fn() -> T>);

impl<T: Internable + GcInternedVisit> Storage for InternedStorage<T> {
    fn len(&self) -> usize {
        T::storage().get().len()
    }

    fn mark(&self, gc: &mut GarbageCollector) {
        let storage = T::storage().get();
        for item in storage {
            let item = item.key();
            let addr = Arc::as_ptr(item).addr();
            if Arc::strong_count(item) > 1 && gc.alive.insert(addr) {
                item.visit_with(gc);
            }
        }
    }

    fn sweep(&self, gc: &GarbageCollector) {
        let storage = T::storage().get();
        gc.sweep_storage(storage, |item| item.as_ptr().addr());
    }
}

struct InternedSliceStorage<T>(PhantomData<fn() -> T>);

impl<T: SliceInternable + GcInternedSliceVisit> Storage for InternedSliceStorage<T> {
    fn len(&self) -> usize {
        T::storage().get().len()
    }

    fn mark(&self, gc: &mut GarbageCollector) {
        let storage = T::storage().get();
        for item in storage {
            let item = item.key();
            let addr = ThinArc::as_ptr(item).addr();
            if ThinArc::strong_count(item) > 1 && gc.alive.insert(addr) {
                T::visit_header(&item.header.header, gc);
                T::visit_slice(&item.slice, gc);
            }
        }
    }

    fn sweep(&self, gc: &GarbageCollector) {
        let storage = T::storage().get();
        gc.sweep_storage(storage, |item| item.as_ptr().addr());
    }
}

pub trait GcInternedVisit {
    fn visit_with(&self, gc: &mut GarbageCollector);
}

pub trait GcInternedSliceVisit: SliceInternable {
    fn visit_header(header: &Self::Header, gc: &mut GarbageCollector);
    fn visit_slice(slice: &[Self::SliceType], gc: &mut GarbageCollector);
}

#[derive(Default)]
pub struct GarbageCollector {
    alive: FxHashSet<usize>,
    storages: Vec<&'static (dyn Storage + Send + Sync)>,
}

impl GarbageCollector {
    pub fn add_storage<T: Internable + GcInternedVisit>(&mut self) {
        const { assert!(T::USE_GC) };

        self.storages.push(&InternedStorage::<T>(PhantomData));
    }

    pub fn add_slice_storage<T: SliceInternable + GcInternedSliceVisit>(&mut self) {
        const { assert!(T::USE_GC) };

        self.storages.push(&InternedSliceStorage::<T>(PhantomData));
    }

    /// Collects unreachable GC-managed interned values.
    ///
    /// # Safety
    ///
    ///  - This cannot be called if there are some not-yet-recorded type values.
    ///  - All storages that can contain live GC-managed values must have been added, and those
    ///    storages must be closed over the GC-managed values reachable from them.
    ///  - [`GcInternedVisit`] and [`GcInternedSliceVisit`] must mark all values reachable from the node.
    pub unsafe fn collect(mut self) {
        if cfg!(feature = "prevent-gc") {
            return;
        }

        let total_nodes = self.storages.iter().map(|storage| storage.len()).sum();
        self.alive.clear();
        self.alive.reserve(total_nodes);

        let storages = std::mem::take(&mut self.storages);

        for &storage in &storages {
            storage.mark(&mut self);
        }

        // Miri doesn't support rayon.
        if cfg!(miri) {
            storages.iter().for_each(|storage| storage.sweep(&self));
        } else {
            storages.par_iter().for_each(|storage| storage.sweep(&self));
        }
    }

    pub fn mark_interned_alive<T: Internable>(
        &mut self,
        interned: InternedRef<'_, T>,
    ) -> ControlFlow<()> {
        const { assert!(T::USE_GC) };

        if interned.strong_count() > 1 {
            return ControlFlow::Break(());
        }
        let addr = interned.as_raw().addr();
        if !self.alive.insert(addr) { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
    }

    pub fn mark_interned_slice_alive<T: SliceInternable>(
        &mut self,
        interned: InternedSliceRef<'_, T>,
    ) -> ControlFlow<()> {
        const { assert!(T::USE_GC) };

        if interned.strong_count() > 1 {
            return ControlFlow::Break(());
        }
        let addr = interned.as_raw().addr();
        if !self.alive.insert(addr) { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
    }

    fn sweep_storage<T: Hash + Eq + Send + Sync>(
        &self,
        storage: &DashMap<T, (), FxBuildHasher>,
        get_addr: impl Fn(&T) -> usize + Send + Sync,
    ) {
        // Miri doesn't support rayon.
        let sweep_shard = |shard: &mut RawTable<(T, SharedValue<()>)>| {
            self.retain_only_alive(shard, |item| get_addr(&item.0));
            shrink_if_sparse(shard, |item| storage.hasher().hash_one(&item.0));
        };
        if cfg!(miri) {
            storage.shards().iter().for_each(|shard| sweep_shard(&mut shard.write()));
        } else {
            storage.shards().par_iter().for_each(|shard| sweep_shard(&mut shard.write()));
        }
    }

    #[inline]
    fn retain_only_alive<T>(&self, map: &mut RawTable<T>, mut get_addr: impl FnMut(&T) -> usize) {
        // This code was copied from DashMap's retain() - which we can't use because we want to run in parallel.
        unsafe {
            // Here we only use `iter` as a temporary, preventing use-after-free
            for bucket in map.iter() {
                let item = bucket.as_mut();
                let addr = get_addr(item);
                if !self.alive.contains(&addr) {
                    map.erase(bucket);
                }
            }
        }
    }
}

/// Fork: give back the buckets a sweep emptied, by the rule an `Interned`'s
/// drop already uses for the refcounted storages (`Interned::drop_slow`): a
/// shard less than half full shrinks to what it holds.
///
/// Without it a swept table keeps the capacity of its fullest moment for the
/// life of the process: erasing a bucket never shrinks a hashbrown table. The
/// trait solver interns its goals and their substitutions at a rate the sweep
/// only catches up with every few minutes, so that fullest moment is several
/// times the live set. Measured on a live daemon over a ~9000-file workspace
/// (2026-11-28, while the bodies of the whole workspace were being inferred):
/// right after a sweep the solver's storages held 64 MB of live values in
/// 322 MB of tables — `GenericArgs` 0.44 M entries in buckets for ~15 M.
///
/// "Half full" is judged by the buckets, not by `RawTable::capacity` as the drop
/// does: `capacity` is entries plus `growth_left`, and an erased bucket that
/// becomes a tombstone (a probe chain runs through it) gives no growth back —
/// a table swept from full to a handful would still report a capacity close to
/// its length and never shrink. Seven eighths is hashbrown's load factor.
///
/// `hasher` must be the hash the storage inserts with: the shrink re-places
/// every entry it keeps, and one placed by another hash is never found again
/// (it would be interned a second time, and pointer equality would break).
fn shrink_if_sparse<T>(map: &mut RawTable<T>, hasher: impl Fn(&T) -> u64) {
    if map.len() * 2 < map.buckets() / 8 * 7 {
        let len = map.len();
        map.shrink_to(len, hasher);
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        GarbageCollector, GcInternedSliceVisit, GcInternedVisit, Interned, InternedSliceRef,
    };

    crate::impl_internable!(String);

    #[test]
    fn simple_interned() {
        let a = Interned::new("abc".to_owned());
        let b = Interned::new("abc".to_owned());
        assert_eq!(a, b);
        assert_eq!(a.as_ref(), b.as_ref());
        assert_eq!(a.as_ref(), a.as_ref());
        assert_eq!(a, a.clone());
        assert_eq!(a, a.clone().clone());
        assert_eq!(b.clone(), a.clone().clone());
        assert_eq!(*a, "abc");
        assert_eq!(*b, "abc");
        assert_eq!(b.as_ref().to_owned(), a);
        let c = Interned::new("def".to_owned());
        assert_ne!(a, c);
        assert_ne!(b, c);
        assert_ne!(b.as_ref(), c.as_ref());
        assert_eq!(*c.as_ref(), "def");
        drop(c);
        assert_eq!(*a, "abc");
        assert_eq!(*b, "abc");
        drop(a);
        assert_eq!(*b, "abc");
        drop(b);
    }

    #[test]
    fn simple_gc() {
        #[derive(Debug, PartialEq, Eq, Hash)]
        struct GcString(String);

        crate::impl_internable!(gc; GcString);

        impl GcInternedVisit for GcString {
            fn visit_with(&self, _gc: &mut GarbageCollector) {}
        }

        crate::impl_slice_internable!(gc; StringSlice, String, u32);
        type InternedSlice = crate::InternedSlice<StringSlice>;

        impl GcInternedSliceVisit for StringSlice {
            fn visit_header(_header: &Self::Header, _gc: &mut GarbageCollector) {}

            fn visit_slice(_slice: &[Self::SliceType], _gc: &mut GarbageCollector) {}
        }

        let (a, d) = {
            let a = Interned::new_gc(GcString("abc".to_owned())).to_owned();
            let b = Interned::new_gc(GcString("abc".to_owned())).to_owned();
            assert_eq!(a, b);
            assert_eq!(a.as_ref(), b.as_ref());
            assert_eq!(a.as_ref(), a.as_ref());
            assert_eq!(a, a.clone());
            assert_eq!(a, a.clone().clone());
            assert_eq!(b.clone(), a.clone().clone());
            assert_eq!(a.0, "abc");
            assert_eq!(b.0, "abc");
            assert_eq!(b.as_ref().to_owned(), a);
            let c = Interned::new_gc(GcString("def".to_owned())).to_owned();
            assert_ne!(a, c);
            assert_ne!(b, c);
            assert_ne!(b.as_ref(), c.as_ref());
            assert_eq!(c.as_ref().0, "def");

            let d = InternedSlice::from_header_and_slice("abc".to_owned(), &[123, 456]);
            let e = InternedSlice::from_header_and_slice("abc".to_owned(), &[123, 456]);
            assert_eq!(d, e);
            assert_eq!(d.to_owned(), e.to_owned());
            assert_eq!(d.header.length, 2);
            assert_eq!(d.header.header, "abc");
            assert_eq!(d.slice, [123, 456]);
            (a, d.to_owned())
        };

        let mut gc = GarbageCollector::default();
        gc.add_slice_storage::<StringSlice>();
        gc.add_storage::<GcString>();
        unsafe { gc.collect() };

        if !cfg!(feature = "prevent-gc") {
            assert_eq!(<GcString as crate::Internable>::storage().get().len(), 1);
            assert_eq!(<StringSlice as crate::SliceInternable>::storage().get().len(), 1);
        }
        assert_eq!(a.0, "abc");
        assert_eq!(d.header.length, 2);
        assert_eq!(d.header.header, "abc");
        assert_eq!(d.slice, [123, 456]);

        drop(a);
        drop(d);

        let mut gc = GarbageCollector::default();
        gc.add_slice_storage::<StringSlice>();
        gc.add_storage::<GcString>();
        unsafe { gc.collect() };

        if !cfg!(feature = "prevent-gc") {
            assert_eq!(<GcString as crate::Internable>::storage().get().len(), 0);
            assert_eq!(<StringSlice as crate::SliceInternable>::storage().get().len(), 0);
        }
    }

    /// Fork (`shrink_if_sparse`): a sweep that empties most of a storage gives
    /// its buckets back, and what it kept is still found by the hash it was
    /// interned with — the same value interns to the same pointer, and no
    /// second copy appears.
    #[test]
    fn a_sweep_gives_back_the_buckets_it_emptied() {
        #[derive(Debug, PartialEq, Eq, Hash)]
        struct Churn(u32);

        crate::impl_internable!(gc; Churn);

        impl GcInternedVisit for Churn {
            fn visit_with(&self, _gc: &mut GarbageCollector) {}
        }

        crate::impl_slice_internable!(gc; ChurnSlice, u32, u32);
        type ChurnInterned = crate::InternedSlice<ChurnSlice>;

        impl GcInternedSliceVisit for ChurnSlice {
            fn visit_header(_header: &Self::Header, _gc: &mut GarbageCollector) {}

            fn visit_slice(_slice: &[Self::SliceType], _gc: &mut GarbageCollector) {}
        }

        // Buckets, not `capacity()`: an erase that leaves a tombstone lowers
        // `capacity()` with the allocation unchanged (see `shrink_if_sparse`).
        fn buckets<K: Eq + std::hash::Hash>(
            map: &dashmap::DashMap<K, (), rustc_hash::FxBuildHasher>,
        ) -> usize {
            map.shards().iter().map(|shard| shard.read().buckets()).sum()
        }

        const KEPT: u32 = 16;
        const INTERNED: u32 = 50_000;
        let kept: Vec<_> = (0..KEPT).map(|i| Interned::new_gc(Churn(i)).to_owned()).collect();
        let kept_slices: Vec<_> = (0..KEPT)
            .map(|i| ChurnInterned::from_header_and_slice(i, &[i, i + 1]).to_owned())
            .collect();
        for i in KEPT..INTERNED {
            let _ = Interned::new_gc(Churn(i));
            let _ = ChurnInterned::from_header_and_slice(i, &[i, i + 1]);
        }
        let values = <Churn as crate::Internable>::storage().get();
        let slices = <ChurnSlice as crate::SliceInternable>::storage().get();
        let before = (buckets(values), buckets(slices));
        assert!(before.0 >= INTERNED as usize && before.1 >= INTERNED as usize, "{before:?}");

        let mut gc = GarbageCollector::default();
        gc.add_slice_storage::<ChurnSlice>();
        gc.add_storage::<Churn>();
        unsafe { gc.collect() };

        if cfg!(feature = "prevent-gc") {
            return;
        }
        assert_eq!((values.len(), slices.len()), (KEPT as usize, KEPT as usize));
        let after = (buckets(values), buckets(slices));
        assert!(
            after.0 * 16 <= before.0 && after.1 * 16 <= before.1,
            "the sweep kept the buckets: {before:?} -> {after:?} for {KEPT} live entries"
        );

        for (i, (value, slice)) in (0..KEPT).zip(kept.iter().zip(&kept_slices)) {
            assert_eq!(Interned::new_gc(Churn(i)), value.as_ref(), "value {i} interned anew");
            assert_eq!(
                ChurnInterned::from_header_and_slice(i, &[i, i + 1]),
                slice.as_ref(),
                "slice {i} interned anew"
            );
        }
        assert_eq!((values.len(), slices.len()), (KEPT as usize, KEPT as usize));
    }

    /// Fork: a table swept from full keeps its erased buckets as tombstones,
    /// which `RawTable::capacity` does not count as room — the shrink must
    /// still happen (`shrink_if_sparse` judges by buckets).
    #[test]
    fn a_table_swept_into_tombstones_still_shrinks() {
        // Identity hash: entry `i` lands in bucket `i`, so the table fills one
        // contiguous run and erasing inside it can only leave tombstones.
        let hash = |v: &u64| *v;
        let mut table = hashbrown::raw::RawTable::<u64>::with_capacity(896);
        let full = table.buckets() / 8 * 7;
        for i in 0..full as u64 {
            table.insert(i, i, hash);
        }
        assert_eq!(table.capacity(), table.len(), "the table is not full");
        let buckets_before = table.buckets();
        for i in 16..full as u64 {
            let bucket = table.find(i, |v| *v == i).unwrap();
            unsafe { table.erase(bucket) };
        }
        assert!(
            table.capacity() <= 2 * table.len(),
            "erasing left free buckets rather than tombstones (capacity {} for {}); the \
             test no longer builds the case it is about",
            table.capacity(),
            table.len()
        );

        super::shrink_if_sparse(&mut table, hash);

        assert!(table.buckets() * 16 <= buckets_before, "{buckets_before} -> {}", table.buckets());
        for i in 0..16u64 {
            assert_eq!(table.get(i, |v| *v == i), Some(&i));
        }
    }

    #[test]
    fn gc_visit() {
        #[derive(PartialEq, Eq, Hash)]
        struct GcInterned(InternedSliceRef<'static, StringSlice>);

        crate::impl_internable!(gc; GcInterned);

        impl GcInternedVisit for GcInterned {
            fn visit_with(&self, gc: &mut GarbageCollector) {
                _ = gc.mark_interned_slice_alive(self.0);
            }
        }

        crate::impl_slice_internable!(gc; StringSlice, String, i32);
        type InternedSlice = crate::InternedSlice<StringSlice>;

        impl GcInternedSliceVisit for StringSlice {
            fn visit_header(_header: &Self::Header, _gc: &mut GarbageCollector) {}

            fn visit_slice(_slice: &[Self::SliceType], _gc: &mut GarbageCollector) {}
        }

        let outer = {
            let inner = InternedSlice::from_header_and_slice("abc".to_owned(), &[123, 456, 789]);
            Interned::new_gc(GcInterned(inner)).to_owned()
        };

        let mut gc = GarbageCollector::default();
        gc.add_slice_storage::<StringSlice>();
        gc.add_storage::<GcInterned>();
        unsafe { gc.collect() };

        if !cfg!(feature = "prevent-gc") {
            assert_eq!(<GcInterned as crate::Internable>::storage().get().len(), 1);
            assert_eq!(<StringSlice as crate::SliceInternable>::storage().get().len(), 1);
        }
        assert_eq!(outer.0.header.header, "abc");
        assert_eq!(outer.0.slice, [123, 456, 789]);

        drop(outer);

        let mut gc = GarbageCollector::default();
        gc.add_slice_storage::<StringSlice>();
        gc.add_storage::<GcInterned>();
        unsafe { gc.collect() };

        if !cfg!(feature = "prevent-gc") {
            assert_eq!(<GcInterned as crate::Internable>::storage().get().len(), 0);
            assert_eq!(<StringSlice as crate::SliceInternable>::storage().get().len(), 0);
        }
    }
}
