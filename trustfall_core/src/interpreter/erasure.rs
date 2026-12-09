//! The types of the pipeline that a query is executed as.
//!
//! A query becomes a pipeline of iterator adaptors, one stage built on top of another.
//! The concrete type of that pipeline depends on the query, so each stage is converted
//! to a single type before the next one is built: its type is erased.
//!
//! The interpreter is generic over which type that is, and over the combinators that build one
//! stage from another. That choice is an [`Erasure`], and it is made by the kind of adapter
//! being queried, which is what lets the interpreter itself be written only once.

/// A choice of the type that stands in for every stage of a query's pipeline.
pub(super) trait Erasure: 'static {
    type Stage<'a, T: 'a>: Iterator<Item = T> + 'a;

    fn filter_map<'a, T: 'a, U: 'a>(
        stage: Self::Stage<'a, T>,
        f: impl FnMut(T) -> Option<U> + 'a,
    ) -> Self::Stage<'a, U>;
}

/// A stage of a query's pipeline, with its type erased by `E`.
///
/// Rust cannot infer `E` from the associated type `E::Stage<'a, T>`, but it can from this type.
/// Without it, every call passing a stage to a function generic over `E` would have to name `E`.
pub(super) struct Erased<'a, E: Erasure, T: 'a>(pub(super) E::Stage<'a, T>);

/// These combinators take precedence over the [`Iterator`] ones with the same names.
/// Each returns a stage that is already erased, ready for the next one to be built on it.
impl<'a, E: Erasure, T: 'a> Erased<'a, E, T> {
    pub(super) fn filter_map<U: 'a>(self, f: impl FnMut(T) -> Option<U> + 'a) -> Erased<'a, E, U> {
        Erased(E::filter_map(self.0, f))
    }
}

impl<'a, E: Erasure, T: 'a> Iterator for Erased<'a, E, T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        self.0.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

/// Erases every stage to the boxed iterator that an [`Adapter`](super::Adapter) consumes
/// and produces.
///
/// Stages then cross to and from the adapter as they are, and the combinators are
/// those of [`Iterator`]: this is the pipeline an interpreter for `Adapter` alone would build.
pub(super) struct BoxedIterators;

impl Erasure for BoxedIterators {
    type Stage<'a, T: 'a> = Box<dyn Iterator<Item = T> + 'a>;

    fn filter_map<'a, T: 'a, U: 'a>(
        stage: Self::Stage<'a, T>,
        f: impl FnMut(T) -> Option<U> + 'a,
    ) -> Self::Stage<'a, U> {
        Box::new(stage.filter_map(f))
    }
}

impl<'a, T: 'a> From<Box<dyn Iterator<Item = T> + 'a>> for Erased<'a, BoxedIterators, T> {
    fn from(iterator: Box<dyn Iterator<Item = T> + 'a>) -> Self {
        Self(iterator)
    }
}

impl<'a, T: 'a> From<Erased<'a, BoxedIterators, T>> for Box<dyn Iterator<Item = T> + 'a> {
    fn from(stage: Erased<'a, BoxedIterators, T>) -> Self {
        stage.0
    }
}
