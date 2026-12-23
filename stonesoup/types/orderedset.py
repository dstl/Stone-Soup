"""Insertion-ordered set.

Iterating a built-in :class:`set` of objects which are hashed by identity (as is the case for
most Stone Soup types, e.g. states, detections and tracks) gives an order which depends on memory
addresses. This varies between runs, and with unrelated changes to code, so any random numbers
drawn while iterating such a set aren't reproducible, even if seeded (see
:mod:`stonesoup.random`). :class:`OrderedSet` instead iterates in insertion order.
"""
from collections.abc import Iterable, MutableSet, Set
from itertools import islice
from typing import TypeVar

__all__ = ['OrderedSet']

T = TypeVar('T')


class OrderedSet(MutableSet[T]):
    """Set which iterates in insertion order.

    This is backed by a :class:`dict` (of keys only), so has similar performance to a built-in
    :class:`set`. It supports the same methods and operators as a :class:`set`, with results
    ordered by the left operand, followed by any new elements from the right operand (e.g.
    ``a | b`` is the elements of ``a`` followed by elements of ``b`` not in ``a``).

    As with a :class:`set`, equality is regardless of order, including with other sets.

    Elements can also be accessed by position, e.g. ``oset[0]``, and position found with
    :meth:`index`, but these are O(n).

    Parameters
    ----------
    iterable : iterable, optional
        Initial elements, in order (with any duplicates only included once).
    """
    __slots__ = ('_dict', )

    def __init__(self, iterable: Iterable[T] = ()):
        self._dict = dict.fromkeys(iterable)

    @classmethod
    def _from_iterable(cls, iterable):
        return cls(iterable)

    def __contains__(self, item):
        return item in self._dict

    def __iter__(self):
        return iter(self._dict)

    def __reversed__(self):
        return reversed(self._dict)

    def __len__(self):
        return len(self._dict)

    def __repr__(self):
        return f"{type(self).__name__}({list(self._dict)!r})" if self \
            else f"{type(self).__name__}()"

    def __reduce__(self):
        return type(self), (list(self._dict), )

    def __getitem__(self, index):
        """Element at position `index` (O(n)), or new set of elements for a slice."""
        if isinstance(index, slice):
            return type(self)(list(self._dict)[index])
        length = len(self._dict)
        if index < 0:
            index += length
        if not 0 <= index < length:
            raise IndexError('OrderedSet index out of range')
        return next(islice(self._dict, index, None))

    def index(self, item: T) -> int:
        """Position of `item` (O(n)), raising :class:`ValueError` if not present."""
        if item in self._dict:
            for position, element in enumerate(self._dict):
                if element == item:
                    return position
        raise ValueError(f'{item!r} is not in OrderedSet')

    # Modification
    def add(self, item: T) -> None:
        """Add an element (to the end, if not already present)."""
        self._dict[item] = None

    def discard(self, item: T) -> None:
        """Remove an element if present."""
        self._dict.pop(item, None)

    def remove(self, item: T) -> None:
        """Remove an element, raising :class:`KeyError` if not present."""
        del self._dict[item]

    def pop(self, last: bool = True) -> T:
        """Remove and return the last element (or first if `last` is `False`)."""
        if not self._dict:
            raise KeyError('pop from an empty set')
        item = next(reversed(self._dict)) if last else next(iter(self._dict))
        del self._dict[item]
        return item

    def clear(self) -> None:
        """Remove all elements."""
        self._dict.clear()

    def copy(self) -> 'OrderedSet[T]':
        """Return a shallow copy."""
        return type(self)(self._dict)

    def update(self, *others: Iterable[T]) -> None:
        """Add elements from all `others`."""
        for other in others:
            self._dict.update(dict.fromkeys(other))

    def intersection_update(self, *others: Iterable) -> None:
        """Keep only elements also in all `others`."""
        for other in others:
            other = other if isinstance(other, (Set, dict)) else set(other)
            self._dict = {item: None for item in self._dict if item in other}

    def difference_update(self, *others: Iterable) -> None:
        """Remove elements in any of `others`."""
        for other in others:
            for item in other:
                self._dict.pop(item, None)

    def symmetric_difference_update(self, other: Iterable[T]) -> None:
        """Keep elements in either, but not both, of this set and `other`."""
        for item in dict.fromkeys(other):
            if item in self._dict:
                del self._dict[item]
            else:
                self._dict[item] = None

    # Non-modifying
    def union(self, *others: Iterable[T]) -> 'OrderedSet[T]':
        """Return new set with elements from this set and all `others`."""
        new = self.copy()
        new.update(*others)
        return new

    def intersection(self, *others: Iterable) -> 'OrderedSet[T]':
        """Return new set with elements common to this set and all `others`."""
        new = self.copy()
        new.intersection_update(*others)
        return new

    def difference(self, *others: Iterable) -> 'OrderedSet[T]':
        """Return new set with elements in this set but not in any of `others`."""
        new = self.copy()
        new.difference_update(*others)
        return new

    def symmetric_difference(self, other: Iterable[T]) -> 'OrderedSet[T]':
        """Return new set with elements in either this set or `other`, but not both."""
        new = self.copy()
        new.symmetric_difference_update(other)
        return new

    def issubset(self, other: Iterable) -> bool:
        """Whether every element is in `other`."""
        other = other if isinstance(other, Set) else set(other)
        return all(item in other for item in self._dict)

    def issuperset(self, other: Iterable) -> bool:
        """Whether every element of `other` is in this set."""
        return all(item in self._dict for item in other)

    # Operators (accepting any iterable, consistent with :class:`collections.abc.Set` mixins)
    def __or__(self, other):
        if not isinstance(other, Iterable):
            return NotImplemented
        return self.union(other)

    def __and__(self, other):
        if not isinstance(other, Iterable):
            return NotImplemented
        return self.intersection(other)

    def __sub__(self, other):
        if not isinstance(other, Iterable):
            return NotImplemented
        return self.difference(other)

    def __xor__(self, other):
        if not isinstance(other, Iterable):
            return NotImplemented
        return self.symmetric_difference(other)

    def __ror__(self, other):
        if not isinstance(other, Iterable):
            return NotImplemented
        return type(self)(other).union(self)

    def __rand__(self, other):
        if not isinstance(other, Iterable):
            return NotImplemented
        return type(self)(other).intersection(self)

    def __rsub__(self, other):
        if not isinstance(other, Iterable):
            return NotImplemented
        return type(self)(other).difference(self)

    def __rxor__(self, other):
        if not isinstance(other, Iterable):
            return NotImplemented
        return type(self)(other).symmetric_difference(self)

    def __ior__(self, other):
        self.update(other)
        return self

    def __iand__(self, other):
        self.intersection_update(other)
        return self

    def __isub__(self, other):
        if other is self:
            self.clear()
        else:
            self.difference_update(other)
        return self

    def __ixor__(self, other):
        if other is self:
            self.clear()
        else:
            self.symmetric_difference_update(other)
        return self
