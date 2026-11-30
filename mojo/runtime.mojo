"""Low-overhead CPU thread pool, static decode arena, and fused Transformer primitives."""
from std.atomic import Atomic, Ordering
from std.ffi import external_call
from std.math import exp, round, sqrt
from std.memory import Allocation, Alignment, Layout, Pointer, alloc, bitcast, dealloc, stack_allocation
from std.sys import llvm_intrinsic
from std.sys.info import CompilationTarget, num_physical_cores, size_of
from hadamard import fwht_block_inplace


comptime CACHE_LINE_BYTES = 64
comptime MAX_RUNTIME_THREADS = 256
comptime _THP_2M_BYTES = 2 * 1024 * 1024
comptime _PROT_READ_WRITE: Int32 = 3
comptime _MAP_PRIVATE_ANON: Int32 = 0x22
comptime _MADV_HUGEPAGE: Int32 = 14
comptime _MPOL_BIND: Int64 = 2
comptime _SYS_MBIND_X86_64: Int64 = 237
comptime _SYS_MBIND_AARCH64: Int64 = 235
comptime ALIGN_64 = Alignment.of[SIMD[DType.float32, 16]]()
comptime _RangeFn = def(Int, Int, Int) abi("C") thin -> None
comptime _PthreadStartFn = def(Int) abi("C") thin -> Int


@always_inline
def _align64(n_bytes: Int) -> Int:
    return (n_bytes + 63) & ~63


@always_inline
def _align4k(n_bytes: Int) -> Int:
    return (n_bytes + 4095) & ~4095


@always_inline
def _next_pow2_min64(dim: Int) -> Int:
    var p = 64
    while p < dim:
        p <<= 1
    return p


@always_inline
def _cpu_pause():
    comptime if CompilationTarget.has_sse4():
        llvm_intrinsic["llvm.x86.sse2.pause", NoneType]()


@always_inline
def _sys_mbind_nr() -> Int64:
    comptime if CompilationTarget.is_x86():
        return _SYS_MBIND_X86_64
    else:
        return _SYS_MBIND_AARCH64


def _numa_mbind_addr(addr: Int, n_bytes: Int, numa_node: Int) -> Int32:
    """Bind virtual address range to a NUMA node via Linux SYS_mbind before first touch."""
    if addr == 0 or n_bytes <= 0 or numa_node < 0 or numa_node >= 64:
        return Int32(0)
    comptime if CompilationTarget.is_linux():
        var mask_buf = stack_allocation[1, UInt64]()
        mask_buf.unsafe_store(0, UInt64(1) << UInt64(numa_node))
        var maxnode = Int64(numa_node + 2)
        var rc = external_call["syscall", Int64](
            _sys_mbind_nr(),
            Int64(addr),
            Int64(n_bytes),
            _MPOL_BIND,
            Int64(Int(mask_buf)),
            maxnode,
            Int64(0),
        )
        return Int32(0) if rc == 0 else Int32(-1)
    else:
        return Int32(-1)


def numa_alloc_thp(n_bytes: Int, numa_node: Int = -1) -> Int:
    """Allocate page-aligned anonymous memory with MADV_HUGEPAGE and optional mbind()."""
    if n_bytes <= 0:
        return 0
    comptime if CompilationTarget.is_linux():
        var mapped_bytes = _align4k(n_bytes)
        var addr = external_call["mmap", Int](
            Int(0),
            Int64(mapped_bytes),
            _PROT_READ_WRITE,
            _MAP_PRIVATE_ANON,
            Int32(-1),
            Int64(0),
        )
        if addr == -1 or addr == 0:
            return 0
        # Issue THP advice and NUMA mbind BEFORE first page fault.
        _ = external_call["madvise", Int32](addr, Int64(mapped_bytes), _MADV_HUGEPAGE)
        if numa_node >= 0:
            _ = _numa_mbind_addr(addr, mapped_bytes, numa_node)
        return addr
    else:
        return 0


def numa_free_thp(addr: Int, n_bytes: Int):
    """Release memory allocated via numa_alloc_thp."""
    if addr == 0 or n_bytes <= 0:
        return
    comptime if CompilationTarget.is_linux():
        var mapped_bytes = _align4k(n_bytes)
        _ = external_call["munmap", Int32](addr, Int64(mapped_bytes))


def detect_numa_node_count() -> Int:
    """Return conservative NUMA node count (at least 1)."""
    var cores = num_physical_cores()
    if cores >= 128:
        return 2
    return 1


def default_num_threads() -> Int:
    """Return the runtime CPU parallelism level, clamped to [1, MAX_RUNTIME_THREADS]."""
    var n = num_physical_cores()
    if n < 1:
        return 1
    if n > MAX_RUNTIME_THREADS:
        return MAX_RUNTIME_THREADS
    return n


trait ParallelItemTask:
    """Per-item work unit executed across contiguous thread partitions."""

    def run(self, idx: Int):
        ...


trait ParallelRangeTask:
    """Contiguous [start, end) slice work unit executed once per thread."""

    def run(self, start: Int, end: Int):
        ...


@fieldwise_init
struct _PoolJob(Copyable, Movable):
    var fn_ptr: _RangeFn
    var ctx_addr: Int
    var n_items: Int
    var active_threads: Int
    var chunk_size: Int
    var use_steal: Int


@fieldwise_init
struct _WorkerArg(Copyable, Movable):
    var state_addr: Int
    var tid: Int


def _nop_range_fn(ctx_addr: Int, start: Int, end: Int) abi("C"):
    _ = ctx_addr
    _ = start
    _ = end


def _range_trampoline[T: ParallelRangeTask](ctx_addr: Int, start: Int, end: Int) abi("C"):
    var ctx = Pointer[T, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    ctx[].run(start, end)


def _item_trampoline[T: ParallelItemTask](ctx_addr: Int, start: Int, end: Int) abi("C"):
    var ctx = Pointer[T, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    for i in range(start, end):
        ctx[].run(i)


def _pool_worker_main(arg_addr: Int) abi("C") -> Int:
    var arg_ptr = Pointer[_WorkerArg, ImmutAnyOrigin](unsafe_from_address=arg_addr)
    var state_addr = arg_ptr[].state_addr
    var tid = arg_ptr[].tid

    var epoch_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr)
    var done_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 64)
    var shut_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 128)
    var job_ptr = Pointer[_PoolJob, ImmutAnyOrigin](unsafe_from_address=state_addr + 192)
    var cursor_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 256)

    comptime _ACTIVE_SPIN_PAUSES = 32768
    comptime _YIELD_SPIN_LIMIT = _ACTIVE_SPIN_PAUSES + 256
    comptime _SHORT_SLEEP_LIMIT = _YIELD_SPIN_LIMIT + 64

    var local_epoch = Int32(0)
    while True:
        var spins = 0
        var cur_epoch = epoch_ptr[].load[ordering=Ordering.ACQUIRE]()
        while cur_epoch == local_epoch:
            if spins < _ACTIVE_SPIN_PAUSES:
                _cpu_pause()
                spins += 1
            elif spins < _YIELD_SPIN_LIMIT:
                _ = external_call["sched_yield", Int32]()
                spins += 1
            elif spins < _SHORT_SLEEP_LIMIT:
                _ = external_call["usleep", Int32](UInt32(50))
                spins += 1
            else:
                _ = external_call["usleep", Int32](UInt32(500))
            cur_epoch = epoch_ptr[].load[ordering=Ordering.ACQUIRE]()

        if shut_ptr[].load[ordering=Ordering.ACQUIRE]() != Int32(0):
            break

        local_epoch = cur_epoch
        var active = job_ptr[].active_threads
        if tid < active:
            var n_items = job_ptr[].n_items
            var f = job_ptr[].fn_ptr
            var ctx = job_ptr[].ctx_addr
            if job_ptr[].use_steal != 0:
                var chunk = job_ptr[].chunk_size
                while True:
                    var start = Int(cursor_ptr[].fetch_add[ordering=Ordering.RELAXED](Int32(chunk)))
                    if start >= n_items:
                        break
                    var end = start + chunk
                    if end > n_items:
                        end = n_items
                    f(ctx, start, end)
            else:
                var base = n_items // active
                var rem = n_items % active
                var start = tid * base + (tid if tid < rem else rem)
                var end = start + base + (1 if tid < rem else 0)
                if start < end:
                    f(ctx, start, end)
        _ = done_ptr[].fetch_add[ordering=Ordering.RELEASE](Int32(1))

    return 0


struct CpuThreadPool(Movable):
    """Persistent POSIX spin-barrier thread pool with static and atomic work-stealing dispatch."""

    var num_threads: Int
    var numa_node: Int
    var _n_workers: Int
    var _epoch: Int32
    var _closed: Bool
    var _state_alloc: Allocation[UInt8, alignment=ALIGN_64]
    var _tids_alloc: Allocation[UInt64, alignment=ALIGN_64]

    def __init__(out self, num_threads: Int = 0, numa_node: Int = -1):
        var req = num_threads if num_threads > 0 else default_num_threads()
        if req < 1:
            req = 1
        elif req > MAX_RUNTIME_THREADS:
            req = MAX_RUNTIME_THREADS
        self.num_threads = req
        self.numa_node = numa_node
        self._n_workers = req - 1
        self._epoch = Int32(0)
        self._closed = False

        # Cache-line isolated slots: epoch(0), done(64), shut(128), job(192), steal_cursor(256), worker_args(320+).
        var state_bytes = _align64(320 + (self._n_workers if self._n_workers > 0 else 1) * 16)
        self._state_alloc = alloc(Layout[UInt8, alignment=ALIGN_64](count=state_bytes))
        var tid_count = self._n_workers if self._n_workers > 0 else 1
        self._tids_alloc = alloc(Layout[UInt64, alignment=ALIGN_64](count=tid_count))

        var base_ptr = self._state_alloc.unsafe_ptr()
        for i in range(state_bytes):
            base_ptr.unsafe_store(i, UInt8(0))

        var state_addr = Int(base_ptr)
        var epoch_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr)
        var done_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 64)
        var shut_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 128)
        var job_ptr = Pointer[_PoolJob, MutAnyOrigin](unsafe_from_address=state_addr + 192)
        var cursor_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 256)
        epoch_ptr[].store[ordering=Ordering.RELAXED](Int32(0))
        done_ptr[].store[ordering=Ordering.RELAXED](Int32(0))
        shut_ptr[].store[ordering=Ordering.RELAXED](Int32(0))
        job_ptr[] = _PoolJob(_nop_range_fn, 0, 0, 1, 1, 0)
        cursor_ptr[].store[ordering=Ordering.RELAXED](Int32(0))

        var start_fn: _PthreadStartFn = _pool_worker_main
        var tids_ptr = self._tids_alloc.unsafe_ptr()
        for w in range(self._n_workers):
            var arg_addr = state_addr + 320 + w * 16
            var arg_ptr = Pointer[_WorkerArg, MutAnyOrigin](unsafe_from_address=arg_addr)
            arg_ptr[] = _WorkerArg(state_addr, w + 1)
            _ = external_call["pthread_create", Int32](
                tids_ptr.unsafe_offset(w),
                0,
                start_fn,
                arg_addr,
            )

    def close(mut self):
        if self._closed:
            return
        self._closed = True
        if self._n_workers > 0:
            var state_addr = Int(self._state_alloc.unsafe_ptr())
            var epoch_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr)
            var shut_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 128)
            shut_ptr[].store[ordering=Ordering.RELEASE](Int32(1))
            self._epoch += Int32(1)
            epoch_ptr[].store[ordering=Ordering.RELEASE](self._epoch)
            var tids_ptr = self._tids_alloc.unsafe_ptr()
            var retval = Int(0)
            for w in range(self._n_workers):
                _ = external_call["pthread_join", Int32](
                    tids_ptr.unsafe_load(w),
                    Pointer(to=retval),
                )

    def __deinit__(deinit self):
        self.close()
        dealloc(self._tids_alloc^)
        dealloc(self._state_alloc^)

    def dispatch_ranges[T: ParallelRangeTask](
        mut self,
        n_items: Int,
        ref task: T,
        max_threads: Int = 0,
        min_items: Int = 8,
    ):
        if n_items <= 0:
            return
        var eff = self.num_threads
        if max_threads > 0 and max_threads < eff:
            eff = max_threads
        if n_items < eff:
            eff = n_items
        if eff <= 1 or n_items < min_items or self._closed:
            task.run(0, n_items)
            return

        var state_addr = Int(self._state_alloc.unsafe_ptr())
        var epoch_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr)
        var done_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 64)
        var job_ptr = Pointer[_PoolJob, MutAnyOrigin](unsafe_from_address=state_addr + 192)

        var tramp: _RangeFn = _range_trampoline[T]
        job_ptr[] = _PoolJob(tramp, Int(Pointer(to=task)), n_items, eff, 0, 0)
        done_ptr[].store[ordering=Ordering.RELAXED](Int32(0))
        self._epoch += Int32(1)
        epoch_ptr[].store[ordering=Ordering.RELEASE](self._epoch)

        var base = n_items // eff
        var rem = n_items % eff
        var end0 = base + (1 if rem > 0 else 0)
        if end0 > 0:
            task.run(0, end0)

        var expected = Int32(self._n_workers)
        while done_ptr[].load[ordering=Ordering.ACQUIRE]() < expected:
            _cpu_pause()

    def dispatch_items[T: ParallelItemTask](
        mut self,
        n_items: Int,
        ref task: T,
        max_threads: Int = 0,
        min_items: Int = 8,
    ):
        if n_items <= 0:
            return
        var eff = self.num_threads
        if max_threads > 0 and max_threads < eff:
            eff = max_threads
        if n_items < eff:
            eff = n_items
        if eff <= 1 or n_items < min_items or self._closed:
            for i in range(n_items):
                task.run(i)
            return

        var state_addr = Int(self._state_alloc.unsafe_ptr())
        var epoch_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr)
        var done_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 64)
        var job_ptr = Pointer[_PoolJob, MutAnyOrigin](unsafe_from_address=state_addr + 192)

        var tramp: _RangeFn = _item_trampoline[T]
        job_ptr[] = _PoolJob(tramp, Int(Pointer(to=task)), n_items, eff, 0, 0)
        done_ptr[].store[ordering=Ordering.RELAXED](Int32(0))
        self._epoch += Int32(1)
        epoch_ptr[].store[ordering=Ordering.RELEASE](self._epoch)

        var base = n_items // eff
        var rem = n_items % eff
        var end0 = base + (1 if rem > 0 else 0)
        for i in range(end0):
            task.run(i)

        var expected = Int32(self._n_workers)
        while done_ptr[].load[ordering=Ordering.ACQUIRE]() < expected:
            _cpu_pause()

    def parallel_for_steal[T: ParallelRangeTask](
        mut self,
        total_tiles: Int,
        chunk_size: Int,
        ref task: T,
        max_threads: Int = 0,
        min_items: Int = 2,
    ):
        """Dispatch [0, total_tiles) in lock-free atomic fetch_add chunks of chunk_size."""
        if total_tiles <= 0:
            return
        var eff_chunk = chunk_size if chunk_size >= 1 else 1
        var eff = self.num_threads
        if max_threads > 0 and max_threads < eff:
            eff = max_threads
        var n_chunks = (total_tiles + eff_chunk - 1) // eff_chunk
        if n_chunks < eff:
            eff = n_chunks
        if eff <= 1 or total_tiles < min_items or n_chunks <= 1 or self._closed:
            task.run(0, total_tiles)
            return

        var state_addr = Int(self._state_alloc.unsafe_ptr())
        var epoch_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr)
        var done_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 64)
        var job_ptr = Pointer[_PoolJob, MutAnyOrigin](unsafe_from_address=state_addr + 192)
        var cursor_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 256)

        var tramp: _RangeFn = _range_trampoline[T]
        job_ptr[] = _PoolJob(tramp, Int(Pointer(to=task)), total_tiles, eff, eff_chunk, 1)
        cursor_ptr[].store[ordering=Ordering.RELAXED](Int32(0))
        done_ptr[].store[ordering=Ordering.RELAXED](Int32(0))
        self._epoch += Int32(1)
        epoch_ptr[].store[ordering=Ordering.RELEASE](self._epoch)

        while True:
            var start = Int(cursor_ptr[].fetch_add[ordering=Ordering.RELAXED](Int32(eff_chunk)))
            if start >= total_tiles:
                break
            var end = start + eff_chunk
            if end > total_tiles:
                end = total_tiles
            task.run(start, end)

        var expected = Int32(self._n_workers)
        while done_ptr[].load[ordering=Ordering.ACQUIRE]() < expected:
            _cpu_pause()


def parallel_for_blocks[func: def(Int) capturing -> None](
    n_items: Int,
    num_threads: Int = 0,
):
    """Execute func(i) across [0, n_items) in contiguous partitions.

    Skips thread partitioning when num_threads <= 1 or n_items < 8. For
    multi-threaded execution across persistent workers with zero per-call
    overhead, prefer CpuThreadPool.dispatch_ranges or parallel_for_blocks
    with a ParallelItemTask/ParallelRangeTask.
    """
    if n_items <= 0:
        return
    var eff = num_threads if num_threads > 0 else default_num_threads()
    if eff <= 1 or n_items < 8:
        for i in range(n_items):
            func(i)
        return
    if n_items < eff:
        eff = n_items
    var base = n_items // eff
    var rem = n_items % eff
    for tid in range(eff):
        var start = tid * base + (tid if tid < rem else rem)
        var end = start + base + (1 if tid < rem else 0)
        for i in range(start, end):
            func(i)


def parallel_for_blocks[T: ParallelItemTask](
    n_items: Int,
    num_threads: Int,
    ref task: T,
    mut pool: CpuThreadPool,
):
    """Execute task.run(i) over [0, n_items) using contiguous slices on pool."""
    pool.dispatch_items(n_items, task, max_threads=num_threads, min_items=8)


def parallel_for_ranges[T: ParallelRangeTask](
    n_items: Int,
    num_threads: Int,
    ref task: T,
    mut pool: CpuThreadPool,
    min_items: Int = 8,
):
    """Execute task.run(start, end) across contiguous slices on pool."""
    pool.dispatch_ranges(n_items, task, max_threads=num_threads, min_items=min_items)


def parallel_for_steal[T: ParallelRangeTask](
    total_tiles: Int,
    chunk_size: Int,
    num_threads: Int,
    ref task: T,
    mut pool: CpuThreadPool,
    min_items: Int = 2,
):
    """Execute task.run(start, end) across tiles using atomic work-stealing on pool."""
    pool.parallel_for_steal(total_tiles, chunk_size, task, max_threads=num_threads, min_items=min_items)


struct CpuDecodeArena(Movable):
    """Single-slab 64-byte-aligned scratch allocator for a full Transformer decode step.

    Allocates once at startup for M_max <= 8 tokens and performs zero heap
    allocations during token generation.
    """

    var m_max: Int
    var hidden_dim: Int
    var n_heads: Int
    var n_kv_heads: Int
    var head_dim: Int
    var padded_head_dim: Int
    var intermediate_dim: Int
    var vocab_size: Int
    var group_size: Int
    var max_in_dim: Int
    var max_in_groups: Int
    var qkv_dim: Int
    var mlp_groups: Int
    var total_bytes: Int

    var _off_x_norm: Int
    var _off_x_rot: Int
    var _off_x_i16: Int
    var _off_x_scales: Int
    var _off_x_sum: Int
    var _off_qkv: Int
    var _off_attn_out: Int
    var _off_gate_up: Int
    var _off_mlp_mid_i16: Int
    var _off_mlp_mid_scales: Int
    var _off_mlp_mid_sum: Int
    var _off_logits: Int
    var numa_node: Int
    var _slab_addr: Int
    var _slab_mapped_bytes: Int
    var _use_mmap: Bool

    var _slab: Allocation[UInt8, alignment=ALIGN_64]

    def __init__(
        out self,
        hidden_dim: Int,
        n_heads: Int,
        n_kv_heads: Int,
        head_dim: Int,
        intermediate_dim: Int,
        vocab_size: Int,
        m_max: Int = 8,
        group_size: Int = 64,
        numa_node: Int = -1,
    ):
        var eff_m = m_max if m_max >= 1 else 1
        if eff_m > 8:
            eff_m = 8
        var eff_grp = group_size if group_size >= 32 else 32
        var pad_hd = _next_pow2_min64(head_dim)
        var attn_dim = n_heads * pad_hd
        var max_in = hidden_dim if hidden_dim >= attn_dim else attn_dim
        var in_groups = (max_in + eff_grp - 1) // eff_grp
        var mlp_grps = (intermediate_dim + eff_grp - 1) // eff_grp
        var qkv_d = (n_heads + 2 * n_kv_heads) * head_dim

        self.m_max = eff_m
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.padded_head_dim = pad_hd
        self.intermediate_dim = intermediate_dim
        self.vocab_size = vocab_size
        self.group_size = eff_grp
        self.max_in_dim = max_in
        self.max_in_groups = in_groups
        self.qkv_dim = qkv_d
        self.mlp_groups = mlp_grps
        self.numa_node = numa_node

        var cursor = 0
        self._off_x_norm = cursor
        cursor += _align64(eff_m * hidden_dim * 4)

        self._off_x_rot = cursor
        cursor += _align64(eff_m * max_in * 4)

        self._off_x_i16 = cursor
        cursor += _align64(eff_m * max_in * 2)

        self._off_x_scales = cursor
        cursor += _align64(eff_m * in_groups * 4)

        self._off_x_sum = cursor
        cursor += _align64(eff_m * in_groups * 4)

        self._off_qkv = cursor
        cursor += _align64(eff_m * qkv_d * 4)

        self._off_attn_out = cursor
        cursor += _align64(eff_m * attn_dim * 4)

        self._off_gate_up = cursor
        cursor += _align64(eff_m * 2 * intermediate_dim * 4)

        self._off_mlp_mid_i16 = cursor
        cursor += _align64(eff_m * intermediate_dim * 2)

        self._off_mlp_mid_scales = cursor
        cursor += _align64(eff_m * mlp_grps * 4)

        self._off_mlp_mid_sum = cursor
        cursor += _align64(eff_m * mlp_grps * 4)

        self._off_logits = cursor
        cursor += _align64(eff_m * vocab_size * 4)

        self.total_bytes = cursor if cursor > 0 else 64
        self._slab_addr = 0
        self._slab_mapped_bytes = 0
        self._use_mmap = False

        if numa_node >= 0 or self.total_bytes >= _THP_2M_BYTES:
            var mapped_addr = numa_alloc_thp(self.total_bytes, numa_node)
            if mapped_addr != 0:
                self._slab_addr = mapped_addr
                self._slab_mapped_bytes = _align4k(self.total_bytes)
                self._use_mmap = True
                self._slab = alloc(Layout[UInt8, alignment=ALIGN_64](count=64))
                return

        self._slab = alloc(Layout[UInt8, alignment=ALIGN_64](count=self.total_bytes))
        self._slab_addr = Int(self._slab.unsafe_ptr())

    def __deinit__(deinit self):
        if self._use_mmap and self._slab_addr != 0:
            numa_free_thp(self._slab_addr, self._slab_mapped_bytes)
        dealloc(self._slab^)

    @always_inline
    def x_norm_f32(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=self._slab_addr + self._off_x_norm
        )

    @always_inline
    def x_rot_f32(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=self._slab_addr + self._off_x_rot
        )

    @always_inline
    def x_i16(self) -> Pointer[Int16, MutAnyOrigin]:
        return Pointer[Int16, MutAnyOrigin](
            unsafe_from_address=self._slab_addr + self._off_x_i16
        )

    @always_inline
    def x_scales(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=self._slab_addr + self._off_x_scales
        )

    @always_inline
    def x_sum(self) -> Pointer[Int32, MutAnyOrigin]:
        return Pointer[Int32, MutAnyOrigin](
            unsafe_from_address=self._slab_addr + self._off_x_sum
        )

    @always_inline
    def qkv_f32(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=self._slab_addr + self._off_qkv
        )

    @always_inline
    def attn_out_f32(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=self._slab_addr + self._off_attn_out
        )

    @always_inline
    def gate_up_f32(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=self._slab_addr + self._off_gate_up
        )

    @always_inline
    def mlp_mid_i16(self) -> Pointer[Int16, MutAnyOrigin]:
        return Pointer[Int16, MutAnyOrigin](
            unsafe_from_address=self._slab_addr + self._off_mlp_mid_i16
        )

    @always_inline
    def mlp_mid_scales(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=self._slab_addr + self._off_mlp_mid_scales
        )

    @always_inline
    def mlp_mid_sum(self) -> Pointer[Int32, MutAnyOrigin]:
        return Pointer[Int32, MutAnyOrigin](
            unsafe_from_address=self._slab_addr + self._off_mlp_mid_sum
        )

    @always_inline
    def logits_f32(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=self._slab_addr + self._off_logits
        )


@always_inline
def _quantize_block_i16_xsum[o_b: ImmOrigin, m_q: MutOrigin](
    buf: Pointer[Float32, o_b],
    dst_i16: Pointer[Int16, m_q],
    group_size: Int,
) -> Tuple[Float32, Int32]:
    """Quantize one L1-resident group of floats to symmetric Int16 [-127, 127] and sum."""
    var vmax = SIMD[DType.float32, 8](0.0)
    var i = 0
    while i + 8 <= group_size:
        vmax = max(vmax, abs(buf.unsafe_load[width=8](i)))
        i += 8
    var amax = vmax.reduce_max()
    while i < group_size:
        var a = abs(buf.unsafe_load(i))
        if a > amax:
            amax = a
        i += 1

    var sc = amax * Float32(1.0 / 127.0) if amax > Float32(1e-8) else Float32(1.0)
    var inv = Float32(127.0) / amax if amax > Float32(1e-8) else Float32(0.0)
    var v_inv = SIMD[DType.float32, 8](inv)
    var v_sum = SIMD[DType.int32, 8](0)

    i = 0
    while i + 8 <= group_size:
        var v = round(buf.unsafe_load[width=8](i) * v_inv).clamp(Float32(-127.0), Float32(127.0))
        var qi = v.cast[DType.int32]()
        v_sum += qi
        dst_i16.unsafe_store[width=8](i, qi.cast[DType.int16]())
        i += 8
    var gsum = v_sum.reduce_add()
    while i < group_size:
        var v = round(buf.unsafe_load(i) * inv)
        if v > Float32(127.0):
            v = Float32(127.0)
        elif v < Float32(-127.0):
            v = Float32(-127.0)
        var qi = Int32(v)
        gsum += qi
        dst_i16.unsafe_store(i, Int16(qi))
        i += 1

    return (sc, gsum)


def cpu_fused_residual_rmsnorm_fwht_i16_xsum[
    m_h: MutOrigin,
    o_r: ImmOrigin,
    o_w: ImmOrigin,
    o_s: ImmOrigin,
    m_q: MutOrigin,
    m_sc: MutOrigin,
    m_sum: MutOrigin,
](
    hidden: Pointer[Float32, m_h],
    res_in: Pointer[Float32, o_r],
    norm_weight: Pointer[Float32, o_w],
    signs: Pointer[Int8, o_s],
    x_i16_out: Pointer[Int16, m_q],
    x_scales_out: Pointer[Float32, m_sc],
    x_sum_out: Pointer[Int32, m_sum],
    m_tokens: Int,
    hidden_dim: Int,
    group_size: Int,
    eps: Float32,
    has_residual: Bool = True,
    has_signs: Bool = True,
    weight_offset: Float32 = Float32(0.0),
):
    """Fused residual add + RMSNorm + signed FWHT + per-group Int16 quant + x_sum in L1."""
    if m_tokens <= 0 or hidden_dim <= 0:
        return
    var n_groups = hidden_dim // group_size
    var inv_dim = Float32(1.0) / Float32(hidden_dim)
    var v_woff = SIMD[DType.float32, 8](weight_offset)
    var block_buf = stack_allocation[256, Float32]()

    for m in range(m_tokens):
        var h_row = hidden.unsafe_offset(m * hidden_dim)
        var r_row = res_in.unsafe_offset(m * hidden_dim)

        var a0 = SIMD[DType.float32, 8](0.0)
        var a1 = SIMD[DType.float32, 8](0.0)
        var a2 = SIMD[DType.float32, 8](0.0)
        var a3 = SIMD[DType.float32, 8](0.0)
        var c = 0
        if has_residual:
            while c + 32 <= hidden_dim:
                var v0 = h_row.unsafe_load[width=8](c) + r_row.unsafe_load[width=8](c)
                var v1 = h_row.unsafe_load[width=8](c + 8) + r_row.unsafe_load[width=8](c + 8)
                var v2 = h_row.unsafe_load[width=8](c + 16) + r_row.unsafe_load[width=8](c + 16)
                var v3 = h_row.unsafe_load[width=8](c + 24) + r_row.unsafe_load[width=8](c + 24)
                h_row.unsafe_store[width=8](c, v0)
                h_row.unsafe_store[width=8](c + 8, v1)
                h_row.unsafe_store[width=8](c + 16, v2)
                h_row.unsafe_store[width=8](c + 24, v3)
                a0 += v0 * v0
                a1 += v1 * v1
                a2 += v2 * v2
                a3 += v3 * v3
                c += 32
            while c + 8 <= hidden_dim:
                var v = h_row.unsafe_load[width=8](c) + r_row.unsafe_load[width=8](c)
                h_row.unsafe_store[width=8](c, v)
                a0 += v * v
                c += 8
            var ss = ((a0 + a1) + (a2 + a3)).reduce_add()
            while c < hidden_dim:
                var v = h_row.unsafe_load(c) + r_row.unsafe_load(c)
                h_row.unsafe_store(c, v)
                ss += v * v
                c += 1
            var rstd = Float32(1.0) / sqrt(ss * inv_dim + eps)
            var v_rstd = SIMD[DType.float32, 8](rstd)

            var q_row = x_i16_out.unsafe_offset(m * hidden_dim)
            var sc_row = x_scales_out.unsafe_offset(m * n_groups)
            var sm_row = x_sum_out.unsafe_offset(m * n_groups)
            for g in range(n_groups):
                var off = g * group_size
                var j = 0
                if has_signs:
                    while j + 8 <= group_size:
                        var hv = h_row.unsafe_load[width=8](off + j)
                        var wv = norm_weight.unsafe_load[width=8](off + j) + v_woff
                        var sv = signs.unsafe_load[width=8](off + j).cast[DType.float32]()
                        block_buf.unsafe_store[width=8](j, hv * v_rstd * wv * sv)
                        j += 8
                    while j < group_size:
                        var hv = h_row.unsafe_load(off + j)
                        var wv = norm_weight.unsafe_load(off + j) + weight_offset
                        var sv = Float32(signs.unsafe_load(off + j))
                        block_buf.unsafe_store(j, hv * rstd * wv * sv)
                        j += 1
                else:
                    while j + 8 <= group_size:
                        var hv = h_row.unsafe_load[width=8](off + j)
                        var wv = norm_weight.unsafe_load[width=8](off + j) + v_woff
                        block_buf.unsafe_store[width=8](j, hv * v_rstd * wv)
                        j += 8
                    while j < group_size:
                        var hv = h_row.unsafe_load(off + j)
                        var wv = norm_weight.unsafe_load(off + j) + weight_offset
                        block_buf.unsafe_store(j, hv * rstd * wv)
                        j += 1
                fwht_block_inplace(block_buf, group_size)
                var qres = _quantize_block_i16_xsum(
                    block_buf, q_row.unsafe_offset(off), group_size
                )
                sc_row.unsafe_store(g, qres[0])
                sm_row.unsafe_store(g, qres[1])
        else:
            while c + 32 <= hidden_dim:
                var v0 = h_row.unsafe_load[width=8](c)
                var v1 = h_row.unsafe_load[width=8](c + 8)
                var v2 = h_row.unsafe_load[width=8](c + 16)
                var v3 = h_row.unsafe_load[width=8](c + 24)
                a0 += v0 * v0
                a1 += v1 * v1
                a2 += v2 * v2
                a3 += v3 * v3
                c += 32
            while c + 8 <= hidden_dim:
                var v = h_row.unsafe_load[width=8](c)
                a0 += v * v
                c += 8
            var ss = ((a0 + a1) + (a2 + a3)).reduce_add()
            while c < hidden_dim:
                var v = h_row.unsafe_load(c)
                ss += v * v
                c += 1
            var rstd = Float32(1.0) / sqrt(ss * inv_dim + eps)
            var v_rstd = SIMD[DType.float32, 8](rstd)

            var q_row = x_i16_out.unsafe_offset(m * hidden_dim)
            var sc_row = x_scales_out.unsafe_offset(m * n_groups)
            var sm_row = x_sum_out.unsafe_offset(m * n_groups)
            for g in range(n_groups):
                var off = g * group_size
                var j = 0
                if has_signs:
                    while j + 8 <= group_size:
                        var hv = h_row.unsafe_load[width=8](off + j)
                        var wv = norm_weight.unsafe_load[width=8](off + j) + v_woff
                        var sv = signs.unsafe_load[width=8](off + j).cast[DType.float32]()
                        block_buf.unsafe_store[width=8](j, hv * v_rstd * wv * sv)
                        j += 8
                    while j < group_size:
                        var hv = h_row.unsafe_load(off + j)
                        var wv = norm_weight.unsafe_load(off + j) + weight_offset
                        var sv = Float32(signs.unsafe_load(off + j))
                        block_buf.unsafe_store(j, hv * rstd * wv * sv)
                        j += 1
                else:
                    while j + 8 <= group_size:
                        var hv = h_row.unsafe_load[width=8](off + j)
                        var wv = norm_weight.unsafe_load[width=8](off + j) + v_woff
                        block_buf.unsafe_store[width=8](j, hv * v_rstd * wv)
                        j += 8
                    while j < group_size:
                        var hv = h_row.unsafe_load(off + j)
                        var wv = norm_weight.unsafe_load(off + j) + weight_offset
                        block_buf.unsafe_store(j, hv * rstd * wv)
                        j += 1
                fwht_block_inplace(block_buf, group_size)
                var qres = _quantize_block_i16_xsum(
                    block_buf, q_row.unsafe_offset(off), group_size
                )
                sc_row.unsafe_store(g, qres[0])
                sm_row.unsafe_store(g, qres[1])


def cpu_fused_swiglu_fwht_i16_xsum[
    o_g: ImmOrigin,
    o_u: ImmOrigin,
    o_s: ImmOrigin,
    m_q: MutOrigin,
    m_sc: MutOrigin,
    m_sum: MutOrigin,
](
    gate: Pointer[Float32, o_g],
    up: Pointer[Float32, o_u],
    signs: Pointer[Int8, o_s],
    out_i16: Pointer[Int16, m_q],
    out_scales: Pointer[Float32, m_sc],
    out_sum: Pointer[Int32, m_sum],
    m_tokens: Int,
    inter_dim: Int,
    group_size: Int,
    row_stride: Int = 0,
    has_signs: Bool = True,
):
    """Fused silu(gate) * up + signed FWHT + Int16 quant + x_sum with zero FP32 DRAM spills."""
    if m_tokens <= 0 or inter_dim <= 0:
        return
    var stride = row_stride if row_stride > 0 else inter_dim
    var n_groups = inter_dim // group_size
    var v_one = SIMD[DType.float32, 8](1.0)
    var block_buf = stack_allocation[256, Float32]()

    for m in range(m_tokens):
        var g_row = gate.unsafe_offset(m * stride)
        var u_row = up.unsafe_offset(m * stride)
        var q_row = out_i16.unsafe_offset(m * inter_dim)
        var sc_row = out_scales.unsafe_offset(m * n_groups)
        var sm_row = out_sum.unsafe_offset(m * n_groups)

        for g in range(n_groups):
            var off = g * group_size
            var j = 0
            if has_signs:
                while j + 8 <= group_size:
                    var gv = g_row.unsafe_load[width=8](off + j)
                    var uv = u_row.unsafe_load[width=8](off + j)
                    var sv = signs.unsafe_load[width=8](off + j).cast[DType.float32]()
                    var sig = v_one / (v_one + exp(-gv))
                    block_buf.unsafe_store[width=8](j, gv * sig * uv * sv)
                    j += 8
                while j < group_size:
                    var gv = g_row.unsafe_load(off + j)
                    var uv = u_row.unsafe_load(off + j)
                    var sv = Float32(signs.unsafe_load(off + j))
                    var sig = Float32(1.0) / (Float32(1.0) + exp(-gv))
                    block_buf.unsafe_store(j, gv * sig * uv * sv)
                    j += 1
            else:
                while j + 8 <= group_size:
                    var gv = g_row.unsafe_load[width=8](off + j)
                    var uv = u_row.unsafe_load[width=8](off + j)
                    var sig = v_one / (v_one + exp(-gv))
                    block_buf.unsafe_store[width=8](j, gv * sig * uv)
                    j += 8
                while j < group_size:
                    var gv = g_row.unsafe_load(off + j)
                    var uv = u_row.unsafe_load(off + j)
                    var sig = Float32(1.0) / (Float32(1.0) + exp(-gv))
                    block_buf.unsafe_store(j, gv * sig * uv)
                    j += 1

            fwht_block_inplace(block_buf, group_size)
            var qres = _quantize_block_i16_xsum(
                block_buf, q_row.unsafe_offset(off), group_size
            )
            sc_row.unsafe_store(g, qres[0])
            sm_row.unsafe_store(g, qres[1])


@always_inline
def r4_quantize_pack_4b[
    scale_dtype: DType = DType.float16,
    o_v: ImmOrigin = ImmutAnyOrigin,
    m_p: MutOrigin = MutAnyOrigin,
    m_s: MutOrigin = MutAnyOrigin,
](
    vec: Pointer[Float32, o_v],
    dst_packed: Pointer[UInt8, m_p],
    dst_scales: Pointer[Scalar[scale_dtype], m_s],
    padded_dim: Int,
):
    """Symmetric group-32 4-bit R4KV quantizer and nibble packer (lo=even, hi=odd, bias +8)."""
    var n_groups = padded_dim >> 5
    var v_eight = SIMD[DType.int32, 8](8)
    for g in range(n_groups):
        var base = g << 5
        var v0 = vec.unsafe_load[width=8](base)
        var v1 = vec.unsafe_load[width=8](base + 8)
        var v2 = vec.unsafe_load[width=8](base + 16)
        var v3 = vec.unsafe_load[width=8](base + 24)
        var amax = max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))).reduce_max()
        var sc = amax * Float32(1.0 / 7.0) if amax > Float32(1e-8) else Float32(1.0)
        var inv = Float32(7.0) / amax if amax > Float32(1e-8) else Float32(0.0)
        dst_scales.unsafe_store(g, sc.cast[scale_dtype]())

        var v_inv = SIMD[DType.float32, 8](inv)
        var p_off = g << 4
        for seg in range(4):
            var xv = vec.unsafe_load[width=8](base + seg * 8)
            var q = round(xv * v_inv).clamp(Float32(-7.0), Float32(7.0)).cast[DType.int32]() + v_eight
            var u = q.cast[DType.uint8]() & UInt8(0x0F)
            var b0 = u[0] | (u[1] << UInt8(4))
            var b1 = u[2] | (u[3] << UInt8(4))
            var b2 = u[4] | (u[5] << UInt8(4))
            var b3 = u[6] | (u[7] << UInt8(4))
            var dst = p_off + seg * 4
            dst_packed.unsafe_store(dst + 0, b0)
            dst_packed.unsafe_store(dst + 1, b1)
            dst_packed.unsafe_store(dst + 2, b2)
            dst_packed.unsafe_store(dst + 3, b3)


@always_inline
def _apply_head_rmsnorm_inplace[m_b: MutOrigin, o_w: ImmOrigin](
    buf: Pointer[Float32, m_b],
    weight: Pointer[Float32, o_w],
    head_dim: Int,
    eps: Float32,
    weight_offset: Float32,
    has_weight: Bool,
):
    var acc = SIMD[DType.float32, 8](0.0)
    var d = 0
    while d + 8 <= head_dim:
        var v = buf.unsafe_load[width=8](d)
        acc += v * v
        d += 8
    var ss = acc.reduce_add()
    while d < head_dim:
        var v = buf.unsafe_load(d)
        ss += v * v
        d += 1
    var rstd = Float32(1.0) / sqrt(ss / Float32(head_dim) + eps)
    var vr = SIMD[DType.float32, 8](rstd)
    var vw = SIMD[DType.float32, 8](weight_offset)
    d = 0
    if has_weight:
        while d + 8 <= head_dim:
            var v = buf.unsafe_load[width=8](d)
            var w = weight.unsafe_load[width=8](d) + vw
            buf.unsafe_store[width=8](d, v * vr * w)
            d += 8
        while d < head_dim:
            buf.unsafe_store(d, buf.unsafe_load(d) * rstd * (weight.unsafe_load(d) + weight_offset))
            d += 1
    else:
        while d + 8 <= head_dim:
            buf.unsafe_store[width=8](d, buf.unsafe_load[width=8](d) * vr)
            d += 8
        while d < head_dim:
            buf.unsafe_store(d, buf.unsafe_load(d) * rstd)
            d += 1


@always_inline
def _apply_head_rope_inplace[m_b: MutOrigin, o_c: ImmOrigin, o_s: ImmOrigin](
    buf: Pointer[Float32, m_b],
    cos_row: Pointer[Float32, o_c],
    sin_row: Pointer[Float32, o_s],
    rope_dim: Int,
    interleaved: Bool,
):
    if rope_dim <= 0:
        return
    var half = rope_dim >> 1
    if not interleaved:
        var d = 0
        while d + 8 <= half:
            var x0 = buf.unsafe_load[width=8](d)
            var x1 = buf.unsafe_load[width=8](d + half)
            var c0 = cos_row.unsafe_load[width=8](d)
            var s0 = sin_row.unsafe_load[width=8](d)
            var c1 = cos_row.unsafe_load[width=8](d + half)
            var s1 = sin_row.unsafe_load[width=8](d + half)
            buf.unsafe_store[width=8](d, x0 * c0 - x1 * s0)
            buf.unsafe_store[width=8](d + half, x1 * c1 + x0 * s1)
            d += 8
        while d < half:
            var x0 = buf.unsafe_load(d)
            var x1 = buf.unsafe_load(d + half)
            var c0 = cos_row.unsafe_load(d)
            var s0 = sin_row.unsafe_load(d)
            var c1 = cos_row.unsafe_load(d + half)
            var s1 = sin_row.unsafe_load(d + half)
            buf.unsafe_store(d, x0 * c0 - x1 * s0)
            buf.unsafe_store(d + half, x1 * c1 + x0 * s1)
            d += 1
    else:
        for i in range(half):
            var idx = i << 1
            var x0 = buf.unsafe_load(idx)
            var x1 = buf.unsafe_load(idx + 1)
            var c = cos_row.unsafe_load(idx)
            var s = sin_row.unsafe_load(idx)
            buf.unsafe_store(idx, x0 * c - x1 * s)
            buf.unsafe_store(idx + 1, x0 * s + x1 * c)


def cpu_fused_qk_norm_rope_r4_pack[
    scale_dtype: DType = DType.float16,
    o_q: ImmOrigin = ImmutAnyOrigin,
    o_k: ImmOrigin = ImmutAnyOrigin,
    o_v: ImmOrigin = ImmutAnyOrigin,
    o_qw: ImmOrigin = ImmutAnyOrigin,
    o_kw: ImmOrigin = ImmutAnyOrigin,
    o_c: ImmOrigin = ImmutAnyOrigin,
    o_sn: ImmOrigin = ImmutAnyOrigin,
    m_qo: MutOrigin = MutAnyOrigin,
    m_kp: MutOrigin = MutAnyOrigin,
    m_ks: MutOrigin = MutAnyOrigin,
    m_vp: MutOrigin = MutAnyOrigin,
    m_vs: MutOrigin = MutAnyOrigin,
](
    q_in: Pointer[Float32, o_q],
    k_in: Pointer[Float32, o_k],
    v_in: Pointer[Float32, o_v],
    q_norm_w: Pointer[Float32, o_qw],
    k_norm_w: Pointer[Float32, o_kw],
    cos_cache: Pointer[Float32, o_c],
    sin_cache: Pointer[Float32, o_sn],
    q_rot_out: Pointer[Float32, m_qo],
    k_packed: Pointer[UInt8, m_kp],
    k_scales: Pointer[Scalar[scale_dtype], m_ks],
    v_packed: Pointer[UInt8, m_vp],
    v_scales: Pointer[Scalar[scale_dtype], m_vs],
    start_pos: Int,
    m_tokens: Int,
    n_q_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_dim: Int,
    max_seq_len: Int,
    norm_eps: Float32 = Float32(1e-6),
    weight_offset: Float32 = Float32(0.0),
    has_q_norm: Bool = False,
    has_k_norm: Bool = False,
    interleaved_rope: Bool = False,
    rotate_q: Bool = True,
    v_norm_eps: Float32 = Float32(0.0),
    q_tok_stride: Int = 0,
    k_tok_stride: Int = 0,
    v_tok_stride: Int = 0,
    rope_pos_base: Int = 0,
):
    """Fused Q/K RMSNorm + RoPE (half-split or interleaved) + FWHT + 4-bit R4KV pack.

    Inputs q_in/k_in/v_in are [M, H, head_dim] (with optional per-token strides
    for packed QKV buffers). q_rot_out is written in [n_q_heads, M, padded_dim]
    layout, and K/V are packed into [n_kv_heads, max_seq_len, padded_dim // 2]
    with group-32 scales in [n_kv_heads, max_seq_len, padded_dim // 32].
    """
    if m_tokens <= 0 or max_seq_len <= 0:
        return
    var padded_dim = _next_pow2_min64(head_dim)
    var n_groups = padded_dim >> 5
    var bpt = padded_dim >> 1
    var qs = q_tok_stride if q_tok_stride > 0 else n_q_heads * head_dim
    var ks = k_tok_stride if k_tok_stride > 0 else n_kv_heads * head_dim
    var vs = v_tok_stride if v_tok_stride > 0 else n_kv_heads * head_dim

    var vec = stack_allocation[256, Float32]()

    for mt in range(m_tokens):
        var tok_pos = start_pos + mt
        var slot_pos = tok_pos if tok_pos < max_seq_len else (tok_pos % max_seq_len)
        var rope_idx = tok_pos - rope_pos_base
        var cos_row = cos_cache.unsafe_offset(rope_idx * rope_dim)
        var sin_row = sin_cache.unsafe_offset(rope_idx * rope_dim)

        # Process Q heads -> q_rot_out[h, mt, :]
        var q_tok_ptr = q_in.unsafe_offset(mt * qs)
        for h in range(n_q_heads):
            var src = q_tok_ptr.unsafe_offset(h * head_dim)
            var d = 0
            while d + 8 <= head_dim:
                vec.unsafe_store[width=8](d, src.unsafe_load[width=8](d))
                d += 8
            while d < head_dim:
                vec.unsafe_store(d, src.unsafe_load(d))
                d += 1
            while d < padded_dim:
                vec.unsafe_store(d, Float32(0.0))
                d += 1

            if has_q_norm:
                _apply_head_rmsnorm_inplace(vec, q_norm_w, head_dim, norm_eps, weight_offset, True)
            if rope_dim > 0:
                _apply_head_rope_inplace(vec, cos_row, sin_row, rope_dim, interleaved_rope)
            if rotate_q:
                fwht_block_inplace(vec, padded_dim)

            var dst = q_rot_out.unsafe_offset((h * m_tokens + mt) * padded_dim)
            d = 0
            while d + 8 <= padded_dim:
                dst.unsafe_store[width=8](d, vec.unsafe_load[width=8](d))
                d += 8
            while d < padded_dim:
                dst.unsafe_store(d, vec.unsafe_load(d))
                d += 1

        # Process K heads -> k_packed / k_scales at [h, slot_pos, :]
        var k_tok_ptr = k_in.unsafe_offset(mt * ks)
        for h in range(n_kv_heads):
            var src = k_tok_ptr.unsafe_offset(h * head_dim)
            var d = 0
            while d + 8 <= head_dim:
                vec.unsafe_store[width=8](d, src.unsafe_load[width=8](d))
                d += 8
            while d < head_dim:
                vec.unsafe_store(d, src.unsafe_load(d))
                d += 1
            while d < padded_dim:
                vec.unsafe_store(d, Float32(0.0))
                d += 1

            if has_k_norm:
                _apply_head_rmsnorm_inplace(vec, k_norm_w, head_dim, norm_eps, weight_offset, True)
            if rope_dim > 0:
                _apply_head_rope_inplace(vec, cos_row, sin_row, rope_dim, interleaved_rope)
            fwht_block_inplace(vec, padded_dim)

            var slot = h * max_seq_len + slot_pos
            r4_quantize_pack_4b[scale_dtype](
                vec,
                k_packed.unsafe_offset(slot * bpt),
                k_scales.unsafe_offset(slot * n_groups),
                padded_dim,
            )

        # Process V heads -> v_packed / v_scales at [h, slot_pos, :]
        var v_tok_ptr = v_in.unsafe_offset(mt * vs)
        for h in range(n_kv_heads):
            var src = v_tok_ptr.unsafe_offset(h * head_dim)
            var d = 0
            while d + 8 <= head_dim:
                vec.unsafe_store[width=8](d, src.unsafe_load[width=8](d))
                d += 8
            while d < head_dim:
                vec.unsafe_store(d, src.unsafe_load(d))
                d += 1
            while d < padded_dim:
                vec.unsafe_store(d, Float32(0.0))
                d += 1

            if v_norm_eps > Float32(0.0):
                _apply_head_rmsnorm_inplace(vec, k_norm_w, head_dim, v_norm_eps, Float32(0.0), False)
            fwht_block_inplace(vec, padded_dim)

            var slot = h * max_seq_len + slot_pos
            r4_quantize_pack_4b[scale_dtype](
                vec,
                v_packed.unsafe_offset(slot * bpt),
                v_scales.unsafe_offset(slot * n_groups),
                padded_dim,
            )


comptime ASYNC_JOB_IDLE: Int32 = 0
comptime ASYNC_JOB_READY: Int32 = 1
comptime ASYNC_JOB_RUNNING: Int32 = 2
comptime ASYNC_JOB_DONE: Int32 = 3
comptime ASYNC_RING_CAP: Int = 64
comptime ASYNC_RING_MASK: Int = ASYNC_RING_CAP - 1
comptime _AsyncJobFn = def(Int) abi("C") thin -> Int32


@fieldwise_init
struct AsyncJobDescriptor(Copyable, Movable):
    """Cache-line-aligned (64-byte) lock-free ring descriptor."""

    var state: Int32
    var status: Int32
    var seq: Int64
    var fn_ptr: _AsyncJobFn
    var ctx_addr: Int
    var pool_ptr: Int
    var aux0: Int64
    var aux1: Int64
    var aux2: Int64


@fieldwise_init
struct _AsyncRingMeta(Copyable, Movable):
    var ring_addr: Int
    var cap: Int
    var mask: Int
    var n_workers: Int


def _nop_async_fn(ctx_addr: Int) abi("C") -> Int32:
    _ = ctx_addr
    return Int32(0)


def _async_ring_worker_main(arg_addr: Int) abi("C") -> Int:
    var arg_ptr = Pointer[_WorkerArg, ImmutAnyOrigin](unsafe_from_address=arg_addr)
    var state_addr = arg_ptr[].state_addr
    var write_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=state_addr)
    var read_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=state_addr + 64)
    var shut_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 128)
    var meta_ptr = Pointer[_AsyncRingMeta, ImmutAnyOrigin](unsafe_from_address=state_addr + 192)

    var ring_addr = meta_ptr[].ring_addr
    var mask = Int64(meta_ptr[].mask)
    var single_worker = meta_ptr[].n_workers == 1
    var spins = 0

    while True:
        var r = read_ptr[].load[ordering=Ordering.ACQUIRE]()
        var w = write_ptr[].load[ordering=Ordering.ACQUIRE]()
        if r >= w:
            if shut_ptr[].load[ordering=Ordering.ACQUIRE]() != Int32(0):
                break
            if spins < 8192:
                _cpu_pause()
                spins += 1
            elif spins < 8704:
                _ = external_call["sched_yield", Int32]()
                spins += 1
            else:
                _ = external_call["usleep", Int32](UInt32(20))
            continue

        var claimed = False
        if single_worker:
            read_ptr[].store[ordering=Ordering.RELEASE](r + Int64(1))
            claimed = True
        else:
            var expected = r
            claimed = read_ptr[].compare_exchange(expected, r + Int64(1))

        if not claimed:
            _cpu_pause()
            continue

        spins = 0
        var job_id = r + Int64(1)
        var slot_addr = ring_addr + Int(r & mask) * CACHE_LINE_BYTES
        var state_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=slot_addr)
        var seq_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=slot_addr + 8)

        var ready_spins = 0
        while True:
            var st = state_ptr[].load[ordering=Ordering.ACQUIRE]()
            if st == ASYNC_JOB_READY and seq_ptr[].load[ordering=Ordering.ACQUIRE]() == job_id:
                break
            if ready_spins < 4096:
                _cpu_pause()
                ready_spins += 1
            else:
                _ = external_call["sched_yield", Int32]()

        state_ptr[].store[ordering=Ordering.RELEASE](ASYNC_JOB_RUNNING)
        var desc_ptr = Pointer[AsyncJobDescriptor, MutAnyOrigin](unsafe_from_address=slot_addr)
        var f = desc_ptr[].fn_ptr
        var ctx = desc_ptr[].ctx_addr
        var rc = f(ctx)
        desc_ptr[].status = rc
        state_ptr[].store[ordering=Ordering.RELEASE](ASYNC_JOB_DONE)

    return 0


struct AsyncSpinPool(Movable):
    """Zero-GIL persistent POSIX spin-pool backed by a 64B-aligned lock-free job ring."""

    var num_workers: Int
    var ring_cap: Int
    var _mask: Int
    var _closed: Bool
    var _state_alloc: Allocation[UInt8, alignment=ALIGN_64]
    var _ring_alloc: Allocation[UInt8, alignment=ALIGN_64]
    var _tids_alloc: Allocation[UInt64, alignment=ALIGN_64]

    def __init__(out self, num_workers: Int = 1, ring_cap: Int = ASYNC_RING_CAP):
        var nw = num_workers if num_workers >= 1 else 1
        if nw > 32:
            nw = 32
        var cap = 16
        while cap < ring_cap and cap < 1024:
            cap <<= 1
        self.num_workers = nw
        self.ring_cap = cap
        self._mask = cap - 1
        self._closed = False

        # Cache-line isolated control block: write_seq(0), read_seq(64), shut(128), meta(192), worker_args(256+).
        var state_bytes = _align64(256 + nw * 16)
        self._state_alloc = alloc(Layout[UInt8, alignment=ALIGN_64](count=state_bytes))
        self._ring_alloc = alloc(Layout[UInt8, alignment=ALIGN_64](count=cap * CACHE_LINE_BYTES))
        self._tids_alloc = alloc(Layout[UInt64, alignment=ALIGN_64](count=nw))

        var state_base = self._state_alloc.unsafe_ptr()
        for i in range(state_bytes):
            state_base.unsafe_store(i, UInt8(0))

        var ring_base = self._ring_alloc.unsafe_ptr()
        for i in range(cap * CACHE_LINE_BYTES):
            ring_base.unsafe_store(i, UInt8(0))

        var ring_addr = Int(ring_base)
        for s in range(cap):
            var dp = Pointer[AsyncJobDescriptor, MutAnyOrigin](
                unsafe_from_address=ring_addr + s * CACHE_LINE_BYTES
            )
            dp[] = AsyncJobDescriptor(
                ASYNC_JOB_IDLE,
                Int32(0),
                Int64(0),
                _nop_async_fn,
                0,
                0,
                Int64(0),
                Int64(0),
                Int64(0),
            )

        var state_addr = Int(state_base)
        var write_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=state_addr)
        var read_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=state_addr + 64)
        var shut_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 128)
        var meta_ptr = Pointer[_AsyncRingMeta, MutAnyOrigin](unsafe_from_address=state_addr + 192)
        write_ptr[].store[ordering=Ordering.RELAXED](Int64(0))
        read_ptr[].store[ordering=Ordering.RELAXED](Int64(0))
        shut_ptr[].store[ordering=Ordering.RELAXED](Int32(0))
        meta_ptr[] = _AsyncRingMeta(ring_addr, cap, self._mask, nw)

        var start_fn: _PthreadStartFn = _async_ring_worker_main
        var tids_ptr = self._tids_alloc.unsafe_ptr()
        for w in range(nw):
            var arg_addr = state_addr + 256 + w * 16
            var arg_ptr = Pointer[_WorkerArg, MutAnyOrigin](unsafe_from_address=arg_addr)
            arg_ptr[] = _WorkerArg(state_addr, w)
            _ = external_call["pthread_create", Int32](
                tids_ptr.unsafe_offset(w),
                0,
                start_fn,
                arg_addr,
            )

    def close(mut self):
        if self._closed:
            return
        self._closed = True
        var state_addr = Int(self._state_alloc.unsafe_ptr())
        var shut_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=state_addr + 128)
        shut_ptr[].store[ordering=Ordering.RELEASE](Int32(1))
        var tids_ptr = self._tids_alloc.unsafe_ptr()
        var retval = Int(0)
        for w in range(self.num_workers):
            _ = external_call["pthread_join", Int32](
                tids_ptr.unsafe_load(w),
                Pointer(to=retval),
            )

    def __deinit__(deinit self):
        self.close()
        dealloc(self._tids_alloc^)
        dealloc(self._ring_alloc^)
        dealloc(self._state_alloc^)

    def reserve_slot(mut self) -> Tuple[Int64, Int]:
        """Reserve the next lock-free ring ticket and wait until its 64B slot is IDLE."""
        if self._closed:
            return (Int64(-1), -1)
        var state_addr = Int(self._state_alloc.unsafe_ptr())
        var write_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=state_addr)
        var ticket = write_ptr[].fetch_add(Int64(1))
        var job_id = ticket + Int64(1)
        var slot_idx = Int(ticket & Int64(self._mask))
        var slot_addr = Int(self._ring_alloc.unsafe_ptr()) + slot_idx * CACHE_LINE_BYTES
        var state_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=slot_addr)

        var spins = 0
        while state_ptr[].load[ordering=Ordering.ACQUIRE]() != ASYNC_JOB_IDLE:
            if spins < 2048:
                _cpu_pause()
                spins += 1
            else:
                _ = external_call["sched_yield", Int32]()

        return (job_id, slot_idx)

    def publish_slot(
        mut self,
        slot_idx: Int,
        job_id: Int64,
        fn_ptr: _AsyncJobFn,
        ctx_addr: Int,
        pool_ptr: Int = 0,
        aux0: Int64 = Int64(0),
        aux1: Int64 = Int64(0),
        aux2: Int64 = Int64(0),
    ):
        """Populate descriptor fields and release-publish the slot to worker threads."""
        var slot_addr = Int(self._ring_alloc.unsafe_ptr()) + slot_idx * CACHE_LINE_BYTES
        var desc_ptr = Pointer[AsyncJobDescriptor, MutAnyOrigin](unsafe_from_address=slot_addr)
        var state_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=slot_addr)
        var seq_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=slot_addr + 8)
        desc_ptr[].status = Int32(0)
        desc_ptr[].fn_ptr = fn_ptr
        desc_ptr[].ctx_addr = ctx_addr
        desc_ptr[].pool_ptr = pool_ptr
        desc_ptr[].aux0 = aux0
        desc_ptr[].aux1 = aux1
        desc_ptr[].aux2 = aux2
        seq_ptr[].store[ordering=Ordering.RELAXED](job_id)
        state_ptr[].store[ordering=Ordering.RELEASE](ASYNC_JOB_READY)

    def submit(
        mut self,
        fn_ptr: _AsyncJobFn,
        ctx_addr: Int,
        pool_ptr: Int = 0,
        aux0: Int64 = Int64(0),
        aux1: Int64 = Int64(0),
        aux2: Int64 = Int64(0),
    ) -> Int64:
        """Non-blocking lock-free submission returning monotonic job_id > 0."""
        var res = self.reserve_slot()
        var job_id = res[0]
        var slot_idx = res[1]
        if job_id <= Int64(0) or slot_idx < 0:
            return Int64(-1)
        self.publish_slot(slot_idx, job_id, fn_ptr, ctx_addr, pool_ptr, aux0, aux1, aux2)
        return job_id

    def poll(self, job_id: Int64) -> Int32:
        """Non-blocking status check for job_id, or -1 if invalid or retired."""
        if job_id <= Int64(0):
            return Int32(-1)
        var slot_idx = Int((job_id - Int64(1)) & Int64(self._mask))
        var slot_addr = Int(self._ring_alloc.unsafe_ptr()) + slot_idx * CACHE_LINE_BYTES
        var state_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=slot_addr)
        var seq_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=slot_addr + 8)
        if seq_ptr[].load[ordering=Ordering.ACQUIRE]() != job_id:
            return Int32(-1)
        return state_ptr[].load[ordering=Ordering.ACQUIRE]()

    def wait(mut self, job_id: Int64) -> Int32:
        """Hybrid spin-then-yield wait for job_id completion, retiring its ring slot."""
        if job_id == Int64(0):
            return Int32(0)
        if job_id < Int64(0):
            return Int32(job_id)
        var slot_idx = Int((job_id - Int64(1)) & Int64(self._mask))
        var slot_addr = Int(self._ring_alloc.unsafe_ptr()) + slot_idx * CACHE_LINE_BYTES
        var state_ptr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=slot_addr)
        var seq_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=slot_addr + 8)
        if seq_ptr[].load[ordering=Ordering.ACQUIRE]() != job_id:
            return Int32(-1)

        var spins = 0
        while state_ptr[].load[ordering=Ordering.ACQUIRE]() != ASYNC_JOB_DONE:
            if spins < 1024:
                _cpu_pause()
                spins += 1
            else:
                _ = external_call["sched_yield", Int32]()

        var desc_ptr = Pointer[AsyncJobDescriptor, MutAnyOrigin](unsafe_from_address=slot_addr)
        var rc = desc_ptr[].status
        seq_ptr[].store[ordering=Ordering.RELAXED](Int64(0))
        state_ptr[].store[ordering=Ordering.RELEASE](ASYNC_JOB_IDLE)
        return rc


def async_job_descriptor_nbytes() -> Int:
    """Return byte size of AsyncJobDescriptor (64 bytes, one cache line)."""
    return size_of[AsyncJobDescriptor]()


def async_spin_pool_create(num_workers: Int = 1, ring_cap: Int = ASYNC_RING_CAP) -> Int:
    """Allocate and start a persistent AsyncSpinPool, returning its opaque pointer."""
    var addr = external_call["malloc", Int](size_of[AsyncSpinPool]())
    if addr == 0:
        return 0
    var ptr = Pointer[AsyncSpinPool, MutAnyOrigin](unsafe_from_address=addr)
    ptr.unsafe_write(AsyncSpinPool(num_workers, ring_cap))
    return addr


def async_spin_pool_destroy(pool_addr: Int):
    """Gracefully join workers and release an AsyncSpinPool created by async_spin_pool_create."""
    if pool_addr == 0:
        return
    var ptr = Pointer[AsyncSpinPool, MutAnyOrigin](unsafe_from_address=pool_addr)
    ptr.unsafe_deinit_pointee()
    _ = external_call["free", NoneType](pool_addr)


@always_inline
def _suffix_propose_z_core[m_z: MutOrigin](
    history_ptr: Pointer[Int32, ImmutAnyOrigin],
    n: Int,
    max_d: Int,
    z_buf: Pointer[Int32, m_z],
    out_draft_ptr: Pointer[Int32, MutAnyOrigin],
) -> Int:
    var last_tok = history_ptr.unsafe_load(n - 1)
    var v_last = SIMD[DType.int32, 8](last_tok)
    var v_zero = SIMD[DType.int32, 8](0)

    z_buf.unsafe_store(0, Int32(0))
    var l = 0
    var r = 0
    var best_len = 0
    var best_avail = 0
    var best_pos = -1

    var i = 1
    while i < n:
        if i >= r and i + 8 <= n:
            var chunk = history_ptr.unsafe_load[width=8](n - 8 - i)
            if not chunk.eq(v_last).reduce_or():
                z_buf.unsafe_store[width=8](i, v_zero)
                i += 8
                continue

        var zi = 0
        if i < r:
            var rem = r - i
            var prev_z = Int(z_buf.unsafe_load(i - l))
            zi = prev_z if prev_z < rem else rem

        while (
            i + zi < n
            and history_ptr.unsafe_load(n - 1 - zi)
            == history_ptr.unsafe_load(n - 1 - (i + zi))
        ):
            zi += 1

        z_buf.unsafe_store(i, Int32(zi))
        if i + zi > r:
            l = i
            r = i + zi

        if zi > 0:
            var avail = i if i < max_d else max_d
            if zi > best_len or (zi == best_len and best_avail < max_d and avail > best_avail):
                best_len = zi
                best_avail = avail
                best_pos = n - 1 - i
        i += 1

    if best_pos < 0 or best_avail <= 0:
        return 0
    for k in range(best_avail):
        out_draft_ptr.unsafe_store(k, history_ptr.unsafe_load(best_pos + 1 + k))
    return best_avail


def cpu_suffix_propose(
    history_ptr: Pointer[Int32, ImmutAnyOrigin],
    history_len: Int32,
    max_draft: Int32,
    out_draft_ptr: Pointer[Int32, MutAnyOrigin],
    out_len_ptr: Pointer[Int32, MutAnyOrigin],
) -> Int32:
    """Exact O(L) SIMD-accelerated longest-suffix match returning up to max_draft tokens."""
    if Int(out_len_ptr) == 0:
        return Int32(-2)
    out_len_ptr.unsafe_store(0, Int32(0))
    var n = Int(history_len)
    var max_d = Int(max_draft)
    if n < 0 or max_d < 0:
        return Int32(-1)
    if n < 2 or max_d == 0:
        return Int32(0)
    if Int(history_ptr) == 0 or Int(out_draft_ptr) == 0:
        return Int32(-2)

    var produced = 0
    if n <= 4096:
        var z_stack = stack_allocation[4096, Int32]()
        produced = _suffix_propose_z_core(history_ptr, n, max_d, z_stack, out_draft_ptr)
    else:
        var z_alloc = alloc(Layout[Int32, alignment=ALIGN_64](count=n))
        produced = _suffix_propose_z_core(
            history_ptr, n, max_d, z_alloc.unsafe_ptr(), out_draft_ptr
        )
        dealloc(z_alloc^)

    out_len_ptr.unsafe_store(0, Int32(produced))
    return Int32(0)


def cpu_fsm_mask_logits(
    logits_ptr: Pointer[Float32, MutAnyOrigin],
    vocab_size: Int32,
    allowed_bitset_ptr: Pointer[UInt8, ImmutAnyOrigin],
) -> Int32:
    """SIMD-vectorized bitmask logit masking setting disallowed tokens to -inf."""
    var v = Int(vocab_size)
    if v < 0:
        return Int32(-1)
    if v == 0:
        return Int32(0)
    if Int(logits_ptr) == 0 or Int(allowed_bitset_ptr) == 0:
        return Int32(-2)

    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var neg_inf_8 = SIMD[DType.float32, 8](neg_inf)
    comptime BIT_MASK_8 = SIMD[DType.uint8, 8](1, 2, 4, 8, 16, 32, 64, 128)
    comptime ZERO_U8 = SIMD[DType.uint8, 8](0)

    var t = 0
    while t + 64 <= v:
        var b8 = allowed_bitset_ptr.unsafe_load[width=8](t >> 3)
        var word = bitcast[DType.uint64, 1](b8)[0]
        if word == UInt64(0):
            comptime for k in range(8):
                logits_ptr.unsafe_store[width=8](t + k * 8, neg_inf_8)
        elif word != UInt64(0xFFFFFFFFFFFFFFFF):
            comptime for k in range(8):
                var bk = b8[k]
                if bk == UInt8(0):
                    logits_ptr.unsafe_store[width=8](t + k * 8, neg_inf_8)
                elif bk != UInt8(0xFF):
                    var allow = (SIMD[DType.uint8, 8](bk) & BIT_MASK_8).ne(ZERO_U8)
                    var cur = logits_ptr.unsafe_load[width=8](t + k * 8)
                    logits_ptr.unsafe_store[width=8](t + k * 8, allow.select(cur, neg_inf_8))
        t += 64

    while t + 8 <= v:
        var bk = allowed_bitset_ptr.unsafe_load(t >> 3)
        if bk == UInt8(0):
            logits_ptr.unsafe_store[width=8](t, neg_inf_8)
        elif bk != UInt8(0xFF):
            var allow = (SIMD[DType.uint8, 8](bk) & BIT_MASK_8).ne(ZERO_U8)
            var cur = logits_ptr.unsafe_load[width=8](t)
            logits_ptr.unsafe_store[width=8](t, allow.select(cur, neg_inf_8))
        t += 8

    if t < v:
        var bk = allowed_bitset_ptr.unsafe_load(t >> 3)
        var bit = 0
        while t < v:
            if ((bk >> UInt8(bit)) & UInt8(1)) == UInt8(0):
                logits_ptr.unsafe_store(t, neg_inf)
            t += 1
            bit += 1

    return Int32(0)

