# distutils: language = c++
# cython: language_level=3
"""Native preparation and serial sweeps over compressed Fenwick paths.

Sorted axis orders bulk-fill Algorithm 5's nested geometry. Last-axis signs share
one canonical geometry with independent aggregate slots. Metadata is discarded after
packing Algorithm 6/7 paths. Only events that can connect an earlier update to a
later query are retained. The reverse sweep transposes them. Values are real for Laplace and complex for Gaussian.
"""

import numpy as np
cimport numpy as cnp
cimport cython
from libc.math cimport isfinite
from libc.stdint cimport int64_t
from libc.string cimport memcpy
from libcpp.vector cimport vector

cnp.import_array()

ctypedef fused scalar_t:
    double
    double complex


cdef extern from *:
    """
    #include <algorithm>
    #include <cstdint>
    #include <limits>
    #include <stdexcept>
    #include <utility>
    #include <vector>

    class FenwickTransposePlan {
        using Index = Py_ssize_t;
        struct Node {
            Index axis, coordinate_begin, coordinate_count;
            Index child_begin, aggregate_begin, representative;
            bool singleton;
        };
        const std::int64_t* ranks_;
        Index n_, dimension_, patterns_, slots_;
        std::vector<Node> nodes_;
        std::vector<std::int64_t> coordinates_;
        std::vector<Index> children_, global_orders_, positions_;

        static Index size(std::size_t count) {
            if (count > static_cast<std::size_t>(std::numeric_limits<Index>::max()))
                throw std::overflow_error("Fenwick metadata exceeds intp indexing");
            return static_cast<Index>(count);
        }
        static Index add(Index a, Index b) {
            if (b > std::numeric_limits<Index>::max() - a)
                throw std::overflow_error("Fenwick metadata exceeds intp indexing");
            return a + b;
        }
        template<class T> static void append(std::vector<T>& out, T value) {
            add(size(out.size()), 1);
            out.push_back(value);
        }
        std::int64_t coordinate(Index point, Index axis, Index pattern) const {
            const std::int64_t rank = ranks_[point * dimension_ + axis];
            return (pattern & (Index(1) << axis)) ? n_ - rank + 1 : rank;
        }
        std::int64_t boundary(Index point, Index axis, Index pattern, bool reverse) const {
            const std::int64_t rank = ranks_[point * dimension_ + axis];
            const bool negative = (pattern & (Index(1) << axis)) != 0;
            return reverse ? (negative ? rank - 1 : n_ - rank + 1)
                           : (negative ? n_ - rank : rank);
        }
        bool equal(Index a, Index b, Index axis, Index pattern) const {
            for (Index j = axis; j < dimension_; ++j)
                if (coordinate(a, j, pattern) != coordinate(b, j, pattern))
                    return false;
            return true;
        }
        void prepare_orders() {
            if (n_ > std::numeric_limits<Index>::max() / dimension_)
                throw std::overflow_error("Fenwick axis orders exceed intp indexing");
            global_orders_.resize(static_cast<std::size_t>(n_ * dimension_));
            positions_.resize(static_cast<std::size_t>(n_));
            std::vector<Index> cursor(static_cast<std::size_t>(add(n_, 1)));
            for (Index axis = 0; axis < dimension_; ++axis) {
                std::fill(cursor.begin(), cursor.end(), 0);
                for (Index point = 0; point < n_; ++point) {
                    const auto rank = ranks_[point * dimension_ + axis];
                    if (rank < 1 || rank > n_) throw std::invalid_argument("invalid Fenwick coordinate rank");
                    ++cursor[static_cast<std::size_t>(rank)];
                }
                Index start = 0;
                for (Index rank = 1; rank <= n_; ++rank) {
                    const Index count = cursor[rank];
                    cursor[rank] = start;
                    start += count;
                }
                for (Index point = 0; point < n_; ++point) {
                    const Index rank = ranks_[point * dimension_ + axis];
                    global_orders_[axis * n_ + cursor[rank]++] = point;
                }
            }
        }
        Index build(const Index* orders, Index count, Index stride, Index axis, Index pattern) {
            const Index remaining = dimension_ - axis;
            bool singleton = true;
            for (Index j = 0; j < remaining; ++j)
                if (coordinate(orders[j * stride], axis + j, pattern) !=
                    coordinate(orders[j * stride + count - 1], axis + j, pattern)) {
                    singleton = false;
                    break;
                }
            const Index id = size(nodes_.size());
            Node node = {axis, 0, 0, 0, -1, orders[0], singleton};
            if (singleton) {
                node.aggregate_begin = slots_;
                slots_ = add(slots_, 1);
                append(nodes_, node);
                return id;
            }
            // Each axis order is already sorted. Repeated IDs at equal coordinates
            // leave the same coordinate-set geometry and Unique(tails)==1 predicate.
            node.coordinate_begin = size(coordinates_.size());
            std::int64_t previous = 0;
            Index local = 0;
            for (Index i = 0; i < count; ++i) {
                const Index point = orders[i];
                const auto value = coordinate(point, axis, pattern);
                if (i == 0 || value != previous) {
                    append(coordinates_, value);
                    ++local;
                }
                positions_[point] = local;
                previous = value;
            }
            node.coordinate_count = local;
            if (remaining == 1) {
                node.aggregate_begin = slots_;
                slots_ = add(slots_, local);
                append(nodes_, node);
                return id;
            }
            // Count and allocate all child memberships once, then preserve each
            // remaining axis's order while filling its contiguous membership slab.
            std::vector<Index> offsets(static_cast<std::size_t>(add(local, 1)), 0);
            for (Index i = 0; i < count; ++i) {
                Index q = positions_[orders[i]];
                while (q <= local) {
                    offsets[q] = add(offsets[q], 1);
                    const Index step = q & -q;
                    if (step > local - q) break;
                    q += step;
                }
            }
            for (Index q = 1; q <= local; ++q) offsets[q] = add(offsets[q], offsets[q - 1]);
            const Index total = offsets[local];
            if (remaining - 1 > std::numeric_limits<Index>::max() / total)
                throw std::overflow_error("Fenwick child memberships exceed intp indexing");
            std::vector<Index> members(static_cast<std::size_t>((remaining - 1) * total));
            std::vector<Index> cursor(static_cast<std::size_t>(local));
            for (Index j = 1; j < remaining; ++j) {
                std::copy(offsets.begin(), offsets.end() - 1, cursor.begin());
                for (Index i = 0; i < count; ++i) {
                    const Index point = orders[j * stride + i];
                    Index q = positions_[point];
                    while (q <= local) {
                        members[(j - 1) * total + cursor[q - 1]++] = point;
                        const Index step = q & -q;
                        if (step > local - q) break;
                        q += step;
                    }
                }
                for (Index q = 0; q < local; ++q)
                    if (cursor[q] != offsets[q + 1]) throw std::logic_error("Fenwick membership count mismatch");
            }
            node.child_begin = size(children_.size());
            children_.resize(static_cast<std::size_t>(add(node.child_begin, local)), -1);
            append(nodes_, node);
            for (Index q = 0; q < local; ++q) {
                const Index child_count = offsets[q + 1] - offsets[q];
                if (child_count) {
                    const Index child = build(members.data() + offsets[q], child_count,
                                              total, axis + 1, pattern);
                    // Never retain vector references across recursive allocation.
                    children_[node.child_begin + q] = child;
                }
            }
            return id;
        }
        void query(Index id, Index point, Index pattern, bool reverse, std::vector<Index>& out) const {
            const Node& node = nodes_[static_cast<std::size_t>(id)];
            const Index physical = reverse ? patterns_ - 1 - pattern : pattern;
            const Index slot_base = slot_offsets[physical];
            if (node.singleton) {
                for (Index axis = node.axis; axis < dimension_; ++axis)
                    if (coordinate(node.representative, axis, physical) > boundary(point, axis, pattern, reverse))
                        return;
                append(out, slot_base + node.aggregate_begin);
                return;
            }
            const auto begin = coordinates_.begin() + node.coordinate_begin;
            const bool mirrored_leaf = node.axis + 1 == dimension_ &&
                                       (physical & (Index(1) << node.axis));
            const auto bound = boundary(point, node.axis, pattern, reverse);
            Index q = static_cast<Index>(std::upper_bound(begin, begin + node.coordinate_count,
                mirrored_leaf ? n_ - bound : bound) - begin);
            if (mirrored_leaf) q = node.coordinate_count - q;
            while (q > 0) {
                if (node.axis + 1 == dimension_) append(out, slot_base + node.aggregate_begin + q - 1);
                else {
                    const Index child = children_[static_cast<std::size_t>(node.child_begin + q - 1)];
                    if (child >= 0) query(child, point, pattern, reverse, out);
                }
                q -= q & -q;
            }
        }
        void update(Index id, Index point, Index pattern, std::vector<Index>& out) const {
            const Node& node = nodes_[static_cast<std::size_t>(id)];
            const Index slot_base = slot_offsets[pattern];
            if (node.singleton) {
                if (!equal(node.representative, point, node.axis, pattern))
                    throw std::logic_error("update outside compressed Fenwick geometry");
                append(out, slot_base + node.aggregate_begin);
                return;
            }
            const auto begin = coordinates_.begin() + node.coordinate_begin;
            const bool leaf = node.axis + 1 == dimension_;
            const auto value = leaf ? ranks_[point * dimension_ + node.axis]
                                    : coordinate(point, node.axis, pattern);
            const auto found = std::lower_bound(begin, begin + node.coordinate_count, value);
            if (found == begin + node.coordinate_count || *found != value)
                throw std::logic_error("update outside compressed Fenwick coordinates");
            Index q = static_cast<Index>(found - begin) + 1;
            if (leaf && (pattern & (Index(1) << node.axis))) q = node.coordinate_count - q + 1;
            while (q <= node.coordinate_count) {
                if (leaf) append(out, slot_base + node.aggregate_begin + q - 1);
                else {
                    const Index child = children_[static_cast<std::size_t>(node.child_begin + q - 1)];
                    if (child < 0) throw std::logic_error("missing compressed Fenwick child");
                    update(child, point, pattern, out);
                }
                const Index step = q & -q;
                if (step > node.coordinate_count - q) break;
                q += step;
            }
        }
        void prune(Index pattern, bool reverse,
                   const std::vector<Index>& qptr, const std::vector<Index>& qnodes,
                   const std::vector<Index>& uptr, const std::vector<Index>& unodes,
                   std::vector<Index>& out_qptr, std::vector<Index>& out_qnodes,
                   std::vector<Index>& out_uptr, std::vector<Index>& out_unodes) const {
            const Index physical = reverse ? patterns_ - 1 - pattern : pattern;
            const Index begin = slot_offsets[physical], count = slot_offsets[physical + 1] - begin;
            const Index qbase = pattern * (n_ + 1), ubase = physical * (n_ + 1);
            std::vector<Index> first_update(static_cast<std::size_t>(count), n_);
            std::vector<Index> last_query(static_cast<std::size_t>(count), -1);
            for (Index i = 0; i < n_; ++i) {
                const Index time = reverse ? n_ - 1 - i : i;
                for (Index e = uptr[ubase + i]; e < uptr[ubase + i + 1]; ++e) {
                    const Index local = unodes[e] - begin;
                    if (local < 0 || local >= count) throw std::logic_error("invalid Fenwick update node");
                    first_update[local] = std::min(first_update[local], time);
                }
                for (Index e = qptr[qbase + i]; e < qptr[qbase + i + 1]; ++e) {
                    const Index local = qnodes[e] - begin;
                    if (local < 0 || local >= count) throw std::logic_error("invalid Fenwick query node");
                    last_query[local] = std::max(last_query[local], time);
                }
            }
            out_qptr[qbase] = size(out_qnodes.size());
            out_uptr[qbase] = size(out_unodes.size());
            for (Index i = 0; i < n_; ++i) {
                const Index time = reverse ? n_ - 1 - i : i;
                for (Index e = qptr[qbase + i]; e < qptr[qbase + i + 1]; ++e)
                    if (time > first_update[qnodes[e] - begin]) append(out_qnodes, qnodes[e]);
                for (Index e = uptr[ubase + i]; e < uptr[ubase + i + 1]; ++e)
                    if (time < last_query[unodes[e] - begin]) append(out_unodes, unodes[e]);
                out_qptr[qbase + i + 1] = size(out_qnodes.size());
                out_uptr[qbase + i + 1] = size(out_unodes.size());
            }
        }
        void validate(const std::vector<Index>& ptr, const std::vector<Index>& ids, bool reverse) const {
            const Index length = size(ids.size());
            Index previous = 0;
            if (ptr.size() != static_cast<std::size_t>(patterns_ * (n_ + 1)))
                throw std::logic_error("invalid Fenwick path pointer shape");
            for (Index pattern = 0; pattern < patterns_; ++pattern) {
                const Index base = pattern * (n_ + 1);
                const Index physical = reverse ? patterns_ - 1 - pattern : pattern;
                const Index low = slot_offsets[physical], high = slot_offsets[physical + 1];
                if (ptr[base] != previous || low < 0 || high < low || high > slots_)
                    throw std::logic_error("invalid Fenwick path boundary");
                for (Index i = 0; i < n_; ++i) {
                    const Index first = ptr[base + i], last = ptr[base + i + 1];
                    if (first < 0 || last < first || last > length)
                        throw std::logic_error("invalid Fenwick path offsets");
                    for (Index e = first; e < last; ++e)
                        if (ids[e] < 0 || ids[e] >= slots_ || ids[e] < low || ids[e] >= high)
                            throw std::logic_error("invalid Fenwick aggregate index");
                }
                previous = ptr[base + n_];
            }
            if (previous != length) throw std::logic_error("unreferenced Fenwick path entries");
        }

      public:
        std::vector<Index> slot_offsets, query_ptr, query_nodes;
        std::vector<Index> update_ptr, update_nodes;
        std::vector<Index> geometry_ids;
        Index geometry_count;

        FenwickTransposePlan(const std::int64_t* ranks, Index n, Index dimension)
            : ranks_(ranks), n_(n), dimension_(dimension), slots_(0) {
            if (n < 1 || dimension < 1 || dimension >= std::numeric_limits<Index>::digits)
                throw std::invalid_argument("invalid compressed Fenwick dimensions");
            patterns_ = Index(1) << dimension;
            const Index row_size = add(n, 1);
            if (patterns_ > std::numeric_limits<Index>::max() / row_size)
                throw std::overflow_error("Fenwick path offsets exceed intp indexing");
            const std::size_t count = static_cast<std::size_t>(patterns_ * row_size);
            query_ptr.resize(count);
            update_ptr.resize(count);
            prepare_orders();
            const Index outer_count = patterns_ >> 1;
            std::vector<Index> roots, geometry_sizes;
            std::vector<Index> orders(global_orders_.size());
            for (Index outer = 0; outer < outer_count; ++outer) {
                for (Index axis = 0; axis < dimension_; ++axis)
                    for (Index i = 0; i < n_; ++i) {
                        const Index source = (outer & (Index(1) << axis)) ? n_ - 1 - i : i;
                        orders[axis * n_ + i] = global_orders_[axis * n_ + source];
                    }
                slots_ = 0;  // Aggregate offsets are local to the shared geometry.
                append(roots, build(orders.data(), n_, n_, 0, outer));
                append(geometry_sizes, slots_);
            }
            geometry_count = size(roots.size());
            slots_ = 0;
            append(slot_offsets, Index(0));
            for (Index pattern = 0; pattern < patterns_; ++pattern) {
                const Index geometry = pattern & (outer_count - 1);
                append(geometry_ids, geometry);
                slots_ = add(slots_, geometry_sizes[geometry]);
                append(slot_offsets, slots_);
            }
            for (Index pattern = 0; pattern < patterns_; ++pattern) {
                const Index base = pattern * row_size;
                query_ptr[base] = size(query_nodes.size());
                update_ptr[base] = size(update_nodes.size());
                for (Index i = 0; i < n; ++i) {
                    query(roots[geometry_ids[pattern]], i, pattern, false, query_nodes);
                    update(roots[geometry_ids[pattern]], i, pattern, update_nodes);
                    query_ptr[base + i + 1] = size(query_nodes.size());
                    update_ptr[base + i + 1] = size(update_nodes.size());
                }
            }
            // The reverse numeric pass transposes the retained forward graph.
            std::vector<Index> fqptr(count), fuptr(count);
            std::vector<Index> fqnodes, funodes;
            for (Index pattern = 0; pattern < patterns_; ++pattern) {
                prune(pattern, false, query_ptr, query_nodes, update_ptr, update_nodes,
                      fqptr, fqnodes, fuptr, funodes);
            }
            query_ptr.swap(fqptr); query_nodes.swap(fqnodes);
            update_ptr.swap(fuptr); update_nodes.swap(funodes);
            validate(query_ptr, query_nodes, false);
            validate(update_ptr, update_nodes, false);
        }
    };
    """
    cdef cppclass FenwickTransposePlan:
        FenwickTransposePlan(const int64_t*, Py_ssize_t, Py_ssize_t) except +
        vector[Py_ssize_t] slot_offsets, query_ptr, query_nodes
        vector[Py_ssize_t] update_ptr, update_nodes
        vector[Py_ssize_t] geometry_ids
        Py_ssize_t geometry_count


cdef object _index_array(const vector[Py_ssize_t]& source):
    cdef cnp.ndarray[cnp.intp_t, ndim=1] result = np.empty(source.size(), dtype=np.intp)
    if source.size():
        memcpy(result.data, &source[0], source.size() * sizeof(Py_ssize_t))
    return result


cdef object _freeze_metadata(object array):
    """Immutable backing prevents callers from re-enabling metadata writes."""
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


cdef inline int _require_finite(scalar_t value) except -1:
    if scalar_t is double:
        if not isfinite(value):
            raise FloatingPointError("nonfinite value in the fenwick Fenwick sum")
    else:
        if not isfinite(value.real) or not isfinite(value.imag):
            raise FloatingPointError("nonfinite value in the fenwick Fenwick sum")
    return 0


cdef class FenwickTopology:
    """Pooled sort, packed Fenwick paths and one contiguous aggregate array."""

    cdef readonly Py_ssize_t N, d, pattern_count, slot_count, geometry_count
    cdef readonly object geometry_ids
    cdef readonly object order, ordered_points, slot_offsets, slot_counts, values
    cdef readonly object query_ptr, query_nodes, update_ptr, update_nodes
    cdef const cnp.intp_t[::1] _slot_offsets, _query_nodes, _update_nodes
    cdef const cnp.intp_t[:, ::1] _query_ptr, _update_ptr
    cdef double[:, ::1] _component_r, _component_i
    cdef double[::1] _prefix_r, _prefix_i
    cdef Py_ssize_t _component_count
    cdef bint _component_complex

    def __init__(self, points, bint real=False):
        cdef Py_ssize_t axis, position, i
        cdef cnp.int64_t rank
        cdef double previous
        cdef double[:, ::1] ordered
        cdef cnp.ndarray[cnp.int64_t, ndim=2, mode="c"] ranks_array
        cdef cnp.int64_t[:, ::1] ranks
        cdef cnp.intp_t[::1] coordinate_order
        cdef FenwickTransposePlan* plan

        if np.iscomplexobj(points):
            raise ValueError("data coordinates must be real")
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] < 1 or not np.all(np.isfinite(points)):
            raise ValueError("points must be a finite array with shape (N, d), d >= 1")
        self.N, self.d = points.shape
        if self.d - 1 >= 8 * sizeof(Py_ssize_t) - 1:
            raise OverflowError("the number of orthants does not fit Py_ssize_t")
        self.pattern_count = (<Py_ssize_t>1) << (self.d - 1)
        self.order = np.asarray(np.argsort(points[:, 0], kind="stable"), dtype=np.intp)
        self.ordered_points = np.ascontiguousarray(points[self.order], dtype=np.float64)
        self.geometry_count = 0
        self.geometry_ids = np.full(self.pattern_count, -1, dtype=np.intp)
        if self.d == 1 or self.N == 0:
            self.slot_offsets = np.zeros(self.pattern_count + 1, dtype=np.intp)
            self.query_ptr = np.zeros((self.pattern_count, self.N + 1), dtype=np.intp)
            self.update_ptr = np.zeros((self.pattern_count, self.N + 1), dtype=np.intp)
            self.query_nodes = np.empty(0, dtype=np.intp)
            self.update_nodes = np.empty(0, dtype=np.intp)
        else:
            ordered = self.ordered_points
            ranks_array = np.empty((self.N, self.d - 1), dtype=np.int64)
            ranks = ranks_array
            for axis in range(1, self.d):
                coordinate_order = np.argsort(self.ordered_points[:, axis], kind="stable")
                rank, previous = 0, 0.0
                for position in range(self.N):
                    i = coordinate_order[position]
                    if position == 0 or ordered[i, axis] != previous:
                        rank += 1
                    ranks[i, axis - 1] = rank
                    previous = ordered[i, axis]
            plan = new FenwickTransposePlan(<const int64_t*>ranks_array.data, self.N, self.d - 1)
            try:
                self.geometry_count = plan.geometry_count
                self.geometry_ids = _index_array(plan.geometry_ids)
                self.slot_offsets = _index_array(plan.slot_offsets)
                self.query_ptr = _index_array(plan.query_ptr).reshape(self.pattern_count, self.N + 1)
                self.update_ptr = _index_array(plan.update_ptr).reshape(self.pattern_count, self.N + 1)
                self.query_nodes = _index_array(plan.query_nodes)
                self.update_nodes = _index_array(plan.update_nodes)
            finally:
                del plan  # RAII frees every temporary native node/vector, even if copying fails.
        self.slot_counts = np.diff(self.slot_offsets)
        self.slot_count = int(self.slot_offsets[-1])
        self.values = np.zeros(self.slot_count, dtype=np.float64 if real else np.complex128)
        self.geometry_ids = _freeze_metadata(self.geometry_ids)
        self.order = _freeze_metadata(self.order)
        self.ordered_points = _freeze_metadata(self.ordered_points)
        self.slot_offsets = _freeze_metadata(self.slot_offsets)
        self.slot_counts = _freeze_metadata(self.slot_counts)
        self.query_ptr = _freeze_metadata(self.query_ptr)
        self.query_nodes = _freeze_metadata(self.query_nodes)
        self.update_ptr = _freeze_metadata(self.update_ptr)
        self.update_nodes = _freeze_metadata(self.update_nodes)
        self._slot_offsets = self.slot_offsets
        self._query_ptr, self._query_nodes = self.query_ptr, self.query_nodes
        self._update_ptr, self._update_nodes = self.update_ptr, self.update_nodes

    def clear(self):
        """Clear aggregates without rebuilding packed paths."""
        self.values.fill(0.0)
        if self._component_count:
            np.asarray(self._component_r).fill(0.0)
            np.asarray(self._component_i).fill(0.0)
            np.asarray(self._prefix_r).fill(0.0)
            np.asarray(self._prefix_i).fill(0.0)

    def release_workspace(self):
        """Release scratch after preparation; a later sweep allocates it lazily."""
        self._component_r = self._component_i = None
        self._prefix_r = self._prefix_i = None
        self._component_count = 0

    cdef bint _component_inputs(
        self, Py_ssize_t pattern, const double[:, ::1] ur,
        const double[:, ::1] ui, const double[:, ::1] qr,
        const double[:, ::1] qi, Py_ssize_t label_count,
    ) except -1:
        cdef Py_ssize_t C = ur.shape[1]
        if pattern < 0 or pattern >= self.pattern_count:
            raise ValueError("pattern is outside the topology's orthants")
        if (C < 1 or ur.shape[0] != self.N or qr.shape[0] != self.N
                or qr.shape[1] != C or label_count != self.N
                or ui.shape[0] != self.N or qi.shape[0] != self.N
                or ui.shape[1] != qi.shape[1] or ui.shape[1] not in (0, C)):
            raise ValueError("factors must have shape (N,C); imaginary factors may have shape (N,0)")
        cdef bint imaginary = ui.shape[1] != 0
        if C != self._component_count or imaginary != self._component_complex:
            self._component_r = np.empty((int(np.max(self.slot_counts, initial=0)), C))
            self._component_i = (np.empty((self._component_r.shape[0], C))
                                 if imaginary else np.empty((0, 0)))
            self._prefix_r = np.empty(C)
            self._prefix_i = np.empty(C if imaginary else 0)
            self._component_count, self._component_complex = C, imaginary
        return imaginary

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    @cython.nonecheck(False)
    cdef void _component_sweep(
        self, Py_ssize_t pattern, const double[:, ::1] ur,
        const double[:, ::1] ui, const double[:, ::1] qr,
        const double[:, ::1] qi, const cnp.uint8_t[::1] labels,
        double[::1] result_r, double[::1] result_i,
        double[:, ::1] rows_r, double[:, ::1] rows_i,
        bint collect_rows, bint reverse, bint imaginary,
    ) except *:
        cdef Py_ssize_t C = ur.shape[1], c, position, i, e, node
        cdef Py_ssize_t base = self._slot_offsets[pattern]
        cdef Py_ssize_t slots = self._slot_offsets[pattern + 1] - base
        cdef const cnp.intp_t[:, ::1] qp = self._update_ptr if reverse else self._query_ptr
        cdef const cnp.intp_t[:, ::1] up = self._query_ptr if reverse else self._update_ptr
        cdef const cnp.intp_t[::1] qn = self._update_nodes if reverse else self._query_nodes
        cdef const cnp.intp_t[::1] un = self._query_nodes if reverse else self._update_nodes
        cdef double[:, ::1] vr = self._component_r, vi = self._component_i
        cdef double[::1] pr = self._prefix_r, pi = self._prefix_i
        cdef double contribution_r, contribution_i
        for c in range(C):
            result_r[c] = result_i[c] = pr[c] = 0.0
            if imaginary:
                pi[c] = 0.0
        for node in range(slots):
            for c in range(C):
                vr[node, c] = 0.0
                if imaginary:
                    vi[node, c] = 0.0
        if self.N < 2:
            return
        for position in range(self.N):
            i = self.N - 1 - position if reverse else position
            if labels[i] > 1:
                raise ValueError("labels must contain only zero and one")
            if labels[i] == 0:
                continue
            if self.d > 1:
                for c in range(C):
                    pr[c] = 0.0
                    if imaginary:
                        pi[c] = 0.0
                for e in range(qp[pattern, i], qp[pattern, i + 1]):
                    node = qn[e] - base
                    for c in range(C):
                        pr[c] += vr[node, c]
                        _require_finite(pr[c])
                        if imaginary:
                            pi[c] += vi[node, c]
                            _require_finite(pi[c])
            for c in range(C):
                _require_finite(ur[i, c]); _require_finite(qr[i, c])
                contribution_r = qr[i, c] * pr[c]
                contribution_i = 0.0
                if imaginary:
                    _require_finite(ui[i, c]); _require_finite(qi[i, c])
                    contribution_r -= qi[i, c] * pi[c]
                    contribution_i = qr[i, c] * pi[c] + qi[i, c] * pr[c]
                result_r[c] += contribution_r
                result_i[c] += contribution_i
                _require_finite(result_r[c]); _require_finite(result_i[c])
                if collect_rows:
                    rows_r[i, c] += contribution_r
                    _require_finite(rows_r[i, c])
                    if imaginary:
                        rows_i[i, c] += contribution_i
                        _require_finite(rows_i[i, c])
                if self.d == 1:
                    pr[c] += ur[i, c]
                    _require_finite(pr[c])
                    if imaginary:
                        pi[c] += ui[i, c]
                        _require_finite(pi[c])
            if self.d > 1:
                for e in range(up[pattern, i], up[pattern, i + 1]):
                    node = un[e] - base
                    for c in range(C):
                        vr[node, c] += ur[i, c]
                        _require_finite(vr[node, c])
                        if imaginary:
                            vi[node, c] += ui[i, c]
                            _require_finite(vi[node, c])

    def sweep_components(
        self, Py_ssize_t pattern, const double[:, ::1] update_r,
        const double[:, ::1] update_i, const double[:, ::1] query_r,
        const double[:, ::1] query_i, const cnp.uint8_t[::1] labels,
        rows_r=None, rows_i=None, bint reverse=False,
    ):
        """One Fenwick walk for all component channels; reverse transposes paths."""
        cdef bint imaginary = self._component_inputs(pattern, update_r, update_i, query_r, query_i, labels.shape[0])
        cdef double[:, ::1] rr = rows_r, ri = rows_i
        cdef Py_ssize_t C = update_r.shape[1]
        if rows_r is not None and (rr.shape[0] != self.N or rr.shape[1] != C):
            raise ValueError("rows_r must have shape (N,C)")
        if rows_r is not None and imaginary and (rows_i is None or ri.shape[0] != self.N or ri.shape[1] != C):
            raise ValueError("rows_i must have shape (N,C) for complex factors")
        cdef double[::1] real = np.empty(C), imag = np.empty(C)
        self._component_sweep(pattern, update_r, update_i, query_r, query_i,
                              labels, real, imag, rr, ri, rows_r is not None, reverse, imaginary)
        return np.asarray(real), np.asarray(imag)

    def sweep_rows_components(
        self, Py_ssize_t pattern, const double[:, ::1] update_r,
        const double[:, ::1] update_i, const double[:, ::1] query_r,
        const double[:, ::1] query_i, const cnp.uint8_t[:, ::1] labels,
    ):
        """Serial label rows with shared component paths and one reusable workspace."""
        cdef bint imaginary = self._component_inputs(pattern, update_r, update_i, query_r, query_i, labels.shape[1])
        cdef Py_ssize_t r
        cdef double[:, ::1] real = np.empty((labels.shape[0], update_r.shape[1]))
        cdef double[:, ::1] imag = np.empty((labels.shape[0], update_r.shape[1]))
        cdef double[:, ::1] rows = None
        for r in range(labels.shape[0]):
            self._component_sweep(pattern, update_r, update_i, query_r, query_i,
                                  labels[r], real[r], imag[r], rows, rows, False, False, imaginary)
        return np.asarray(real), np.asarray(imag)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    @cython.nonecheck(False)
    cdef scalar_t _sweep(
        self, Py_ssize_t pattern,
        const scalar_t[::1] update_factor,
        const scalar_t[::1] query_factor,
        const cnp.uint8_t[::1] labels,
        scalar_t[::1] row_values,
        bint collect_rows, bint reverse,
    ) except *:
        cdef Py_ssize_t position, i, e, node, tree_index = pattern
        cdef const cnp.intp_t[::1] slot_offsets
        cdef const cnp.intp_t[:, ::1] query_ptr, update_ptr
        cdef const cnp.intp_t[::1] query_nodes, update_nodes
        cdef scalar_t[::1] values
        cdef scalar_t prefix = 0.0, result = 0.0, contribution, update, query

        if pattern < 0 or pattern >= self.pattern_count:
            raise ValueError("pattern is outside the topology's orthants")
        if update_factor.shape[0] != self.N or query_factor.shape[0] != self.N or labels.shape[0] != self.N:
            raise ValueError("factors and labels must have length N")
        if self.d > 1 and self.N > 0:
            tree_index = pattern
            slot_offsets, values = self._slot_offsets, self.values
            update_ptr = self._query_ptr if reverse else self._update_ptr
            update_nodes = self._query_nodes if reverse else self._update_nodes
            for i in range(slot_offsets[tree_index], slot_offsets[tree_index + 1]):
                values[i] = 0.0
            query_ptr = self._update_ptr if reverse else self._query_ptr
            query_nodes = self._update_nodes if reverse else self._query_nodes
        if self.N < 2:
            return 0.0

        for position in range(self.N):
            i = self.N - 1 - position if reverse else position
            if labels[i] > 1:
                raise ValueError("labels must contain only zero and one")
            if labels[i] == 0:
                continue
            update, query = update_factor[i], query_factor[i]
            _require_finite(update)
            _require_finite(query)
            if self.d > 1:
                prefix = 0.0
                for e in range(query_ptr[pattern, i], query_ptr[pattern, i + 1]):
                    prefix += values[query_nodes[e]]
                    _require_finite(prefix)
            contribution = query * prefix
            result += contribution
            _require_finite(result)
            if collect_rows:
                row_values[i] += contribution
                _require_finite(row_values[i])
            if self.d == 1:
                prefix += update
                _require_finite(prefix)
            else:
                for e in range(update_ptr[pattern, i], update_ptr[pattern, i + 1]):
                    node = update_nodes[e]
                    values[node] += update
                    _require_finite(values[node])
        return result

    def sweep(
        self, Py_ssize_t pattern,
        const scalar_t[::1] update_factor,
        const scalar_t[::1] query_factor,
        const cnp.uint8_t[::1] labels,
        rows=None, bint reverse=False,
    ):
        """One label row; reverse transposes paths with the caller's swapped factors."""
        cdef scalar_t[::1] row_values = None
        if rows is not None:
            row_values = rows
            if row_values.shape[0] != self.N:
                raise ValueError("rows must have length N")
        return self._sweep(pattern, update_factor, query_factor, labels,
                           row_values, rows is not None, reverse)

    def sweep_rows(
        self, Py_ssize_t pattern,
        const scalar_t[::1] update_factor,
        const scalar_t[::1] query_factor,
        const cnp.uint8_t[:, ::1] labels,
    ):
        """Process sorted label rows serially, reusing one reset state buffer."""
        cdef Py_ssize_t r
        cdef scalar_t[::1] row_values = None
        cdef object result = np.empty(labels.shape[0], dtype=self.values.dtype)
        cdef scalar_t[::1] result_view = result
        if labels.shape[1] != self.N:
            raise ValueError("labels must have shape (R, N)")
        for r in range(labels.shape[0]):
            result_view[r] = self._sweep(pattern, update_factor, query_factor,
                                    labels[r], row_values, False, False)
        return result


def prepare_topology(points, real=False):
    """Prepare ranks and compressed Algorithm 6/7 paths in native buffers."""
    return FenwickTopology(points, real=real)
