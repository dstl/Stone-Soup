import copy
import pickle

import pytest

from ..orderedset import OrderedSet


def test_order():
    oset = OrderedSet([3, 1, 2, 1])
    assert list(oset) == [3, 1, 2]
    assert list(reversed(oset)) == [2, 1, 3]
    assert len(oset) == 3
    assert 1 in oset and 4 not in oset

    oset.add(0)
    oset.add(3)  # Already present, so position unchanged
    assert list(oset) == [3, 1, 2, 0]

    oset.discard(1)
    oset.discard(5)  # Not present
    assert list(oset) == [3, 2, 0]
    oset.remove(2)
    with pytest.raises(KeyError):
        oset.remove(2)
    assert list(oset) == [3, 0]


def test_pop_clear_copy():
    oset = OrderedSet([1, 2, 3])
    assert oset.pop() == 3
    assert oset.pop(last=False) == 1
    assert list(oset) == [2]

    copied = oset.copy()
    copied.add(4)
    assert list(oset) == [2] and list(copied) == [2, 4]

    oset.clear()
    assert not oset
    with pytest.raises(KeyError):
        oset.pop()


def test_equality():
    assert OrderedSet([1, 2, 3]) == OrderedSet([3, 2, 1])
    assert OrderedSet([1, 2, 3]) == {3, 2, 1}
    assert {3, 2, 1} == OrderedSet([1, 2, 3])
    assert OrderedSet([1, 2, 3]) == frozenset({1, 2, 3})
    assert OrderedSet([1, 2]) != OrderedSet([1, 2, 3])
    assert OrderedSet([1, 2]) != [1, 2]  # Not a set
    assert OrderedSet([1]) <= OrderedSet([1, 2])
    assert OrderedSet([1, 2]) > {1}
    assert OrderedSet([1]).isdisjoint([2])


def test_operators():
    a = OrderedSet([4, 1, 3])
    b = OrderedSet([3, 5, 4, 6])
    assert list(a | b) == [4, 1, 3, 5, 6]
    assert list(a & b) == [4, 3]
    assert list(a - b) == [1]
    assert list(a ^ b) == [1, 5, 6]
    assert list(a.union([7], (8, 4))) == [4, 1, 3, 7, 8]
    assert list(a.intersection(b, [3])) == [3]
    assert list(a.difference([1], [3])) == [4]
    assert list(a.symmetric_difference([1, 9])) == [4, 3, 9]
    assert a.issubset([1, 3, 4, 5]) and not a.issubset([1])
    assert a.issuperset([1, 3]) and not a.issuperset([2])
    # Unchanged
    assert list(a) == [4, 1, 3]

    # With built-in sets either side (results ordered by left operand where it's ordered)
    for result in (a | {6}, a & {1, 4}, a - {4}, a ^ {1}, {9} | a, {1, 3} & a, {1, 2} - a,
                   {1, 2} ^ a):
        assert isinstance(result, OrderedSet)
    assert list(a - {4}) == [1, 3]


def test_inplace_operators():
    a = OrderedSet([4, 1, 3])
    a |= [5, 1]
    assert list(a) == [4, 1, 3, 5]
    a &= {1, 3, 5}
    assert list(a) == [1, 3, 5]
    a -= [3]
    assert list(a) == [1, 5]
    a ^= [5, 2]
    assert list(a) == [1, 2]
    a -= a
    assert not a

    b = OrderedSet([1, 2])
    b.update([3], [4, 1])
    b.difference_update([1], [4])
    b.intersection_update([2, 3, 5])
    b.symmetric_difference_update([3, 7])
    assert list(b) == [2, 7]


def test_repr_pickle_copy():
    oset = OrderedSet(['b', 'a'])
    assert repr(oset) == "OrderedSet(['b', 'a'])"
    assert repr(OrderedSet()) == "OrderedSet()"
    for new in (pickle.loads(pickle.dumps(oset)), copy.copy(oset), copy.deepcopy(oset)):
        assert isinstance(new, OrderedSet)
        assert list(new) == ['b', 'a']
        assert new is not oset


def test_unhashable_and_generic():
    with pytest.raises(TypeError):
        hash(OrderedSet())
    assert OrderedSet[int] is not None  # Subscriptable for type hints


def test_identity_hashed_order():
    # Objects hashed by identity iterate in insertion order (unlike a built-in set)
    objects = [object() for _ in range(1000)]
    assert list(OrderedSet(objects)) == objects


def test_indexing():
    oset = OrderedSet(['a', 'b', 'c'])
    assert oset[0] == 'a' and oset[2] == 'c' and oset[-1] == 'c' and oset[-3] == 'a'
    for index in (3, -4):
        with pytest.raises(IndexError):
            oset[index]
    assert isinstance(oset[1:], OrderedSet) and list(oset[1:]) == ['b', 'c']
    assert oset.index('b') == 1
    with pytest.raises(ValueError):
        oset.index('d')
