/*!
 *  \file lower_shared_barrier.cc
 *  \brief Convert shared.barrier buffers to plain shared + ptx init.
 */
#include "cuda/op/builtin.h"
#include "support/check.h"
#include "tvm/ir/type.h"
#include <tvm/arith/analyzer.h>
#include <tvm/ir/cast.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>

namespace tvm {
namespace tl {

namespace attr {
// BlockAttr, Recording the arrive counts for each barrier allocation
constexpr const char *kBarrierInit = "barrier_init";
} // namespace attr

using namespace tirx;
using namespace ffi;

class SharedBarrierRewriter : public StmtExprMutator {
public:
  static Stmt Rewrite(Stmt body, bool disable_shuffle_elect = false,
                      bool warp_parallel_init = false) {
    SharedBarrierRewriter rewriter(disable_shuffle_elect, warp_parallel_init);
    return rewriter(std::move(body));
  }

private:
  SharedBarrierRewriter(bool disable_shuffle_elect, bool warp_parallel_init)
      : disable_shuffle_elect_(disable_shuffle_elect),
        warp_parallel_init_(warp_parallel_init) {}

  Stmt VisitStmt_(const SBlockNode *op) final {
    SBlock block = GetRef<SBlock>(op);
    Array<Buffer> alloc_buffers = op->alloc_buffers;

    // Record the mapping from buffer data var to buffer for later lookup
    for (auto buffer : alloc_buffers) {
      buffer_map_.insert({buffer->data, buffer});
    }
    for (auto match_buffer : op->match_buffers) {
      buffer_map_.insert({match_buffer->buffer->data, match_buffer->buffer});
    }

    // Only check buffers allocated in THIS block, not accumulated from parent
    // blocks
    Array<Buffer> barrier_buffers;
    for (auto buffer : alloc_buffers) {
      const auto *ptr_type =
          buffer->data->type_annotation.as<PointerTypeNode>();
      if (!ptr_type)
        continue;
      auto storage_scope = ptr_type->storage_scope;
      if (storage_scope == "shared.barrier" ||
          storage_scope == "shared.cluster_barrier") {
        barrier_buffers.push_back(buffer);
        if (storage_scope == "shared.cluster_barrier") {
          has_cluster_barrier_ = true;
        }
      }
    }

    if (barrier_buffers.empty()) {
      return StmtExprMutator::VisitStmt_(op);
    }

    ICHECK(thread_var_.defined()) << "thread_var_ is not defined";

    for (auto buffer : barrier_buffers) {
      buffer_data_to_buffer_.Set(buffer->data, buffer);
    }

    /*
    Transform:
        mbarrier_list = T.alloc_barrier(arrive_counts: list[int], "handle",
    scope="shared.barrier")

    into:
        # This is emitted by the definition of T.alloc_barrier
        mbarrier_list = T.alloc_buffer(len(arrive_counts), "handle",
    scope="shared.barrier")

        # This is emitted by this pass
        if tx == 0:
          for i in range(len(arrive_counts)):
            T.ptx_init_barrier_thread_count(mbarrier_list[i], arrive_counts[i])
    */

    // Extract the arrive counts from the block attr "barrier_init"
    // The attr is a Map<Var, Array<PrimExpr>> where key is buffer.data and
    // value is arrive counts
    ICHECK(op->annotations.count(attr::kBarrierInit))
        << "barrier_init is not defined";
    auto barrier_init_map = op->annotations.Get(attr::kBarrierInit)
                                ->as<Map<Var, Array<PrimExpr>>>()
                                .value();

    // Create init calls for each barrier buffer
    // Initialize each barrier element with its respective arrive count
    Array<Stmt> init_mbarrier_calls_;
    // (buffer, arrive_counts) —— warp 并行分支按 buffer 成组发射
    std::vector<std::pair<Buffer, Array<PrimExpr>>> per_buffer_inits_;
    for (auto buffer : barrier_buffers) {
      auto data = buffer->data;
      ICHECK(barrier_init_map.count(data))
          << "Barrier buffer " << buffer->name
          << " not found in barrier_init annotation";
      auto arrive_counts = barrier_init_map.at(data);
      ICHECK(arrive_counts.size() ==
             static_cast<size_t>(buffer->shape[0].as<IntImmNode>()->value))
          << "The number of arrive counts (" << arrive_counts.size()
          << ") must match the barrier buffer size (" << buffer->shape[0]
          << ") for buffer " << buffer->name;

      for (size_t i = 0; i < arrive_counts.size(); i++) {
        auto call =
            Call(DataType::Handle(), builtin::ptx_init_barrier_thread_count(),
                 {BufferLoad(buffer,
                             {IntImm(DataType::Int(32), static_cast<int>(i))}),
                  arrive_counts[i]});
        init_mbarrier_calls_.push_back(Evaluate(call));
      }
      per_buffer_inits_.emplace_back(buffer, arrive_counts);
    }
    if (init_mbarrier_calls_.empty())
      return block;

    Array<Stmt> new_body;
    if (warp_parallel_init_) {
      // 一个 warp 的 32 个 lane 协作初始化，照 flashinfer
      // `flashkda_bf16_fused_m128.cu:708-762`：`if (warp == 10)` 之内
      // 每个 buffer 一条 `for (bar = lane; bar < N; bar += 32)`。
      // 同一 buffer 内到达数不一致时退回逐元素（用 lane 谓词分派），
      // 保证任何形状都能表达。
      Array<Stmt> warp_body;
      for (auto &kv : per_buffer_inits_) {
        const Buffer &buffer = kv.first;
        const Array<PrimExpr> &counts = kv.second;
        bool uniform = true;
        for (size_t i = 1; i < counts.size(); i++) {
          const auto *a = counts[0].as<IntImmNode>();
          const auto *b = counts[i].as<IntImmNode>();
          if (!a || !b || a->value != b->value) {
            uniform = false;
            break;
          }
        }
        int n = static_cast<int>(counts.size());
        if (uniform && n > 1) {
          // for (bar = lane; bar < n; bar += 32) —— 展开成 ceil(n/32) 轮，
          // 每轮 idx = lane + it*32，越界的轮次由谓词挡掉。
          Var it("bar_it", DataType::Int(32));
          PrimExpr idx = thread_var_->var + it * 32;
          Stmt guarded = IfThenElse(
              LT(idx, IntImm(DataType::Int(32), n)),
              Evaluate(Call(DataType::Handle(),
                            builtin::ptx_init_barrier_thread_count(),
                            {BufferLoad(buffer, {idx}), counts[0]})),
              Stmt());
          int iters = (n + 31) / 32;
          warp_body.push_back(
              For(it, IntImm(DataType::Int(32), 0),
                  IntImm(DataType::Int(32), iters), ForKind::kUnrolled,
                  guarded));
        } else {
          for (int i = 0; i < n; i++) {
            warp_body.push_back(IfThenElse(
                EQ(thread_var_->var, IntImm(DataType::Int(32), i % 32)),
                Evaluate(Call(DataType::Handle(),
                              builtin::ptx_init_barrier_thread_count(),
                              {BufferLoad(buffer,
                                          {IntImm(DataType::Int(32), i)}),
                               counts[i]})),
                Stmt()));
          }
        }
      }
      new_body.push_back(IfThenElse(
          LT(thread_var_->var, IntImm(DataType::Int(32), 32)),
          warp_body.size() == 1 ? warp_body[0] : SeqStmt(warp_body), Stmt()));
    } else {
      PrimExpr condition;
      if (!disable_shuffle_elect_) {
        condition = Call(DataType::Bool(), tl_shuffle_elect(), {0});
      } else {
        condition = EQ(thread_var_->var, 0);
      }
      new_body.push_back(IfThenElse(condition,
                                    init_mbarrier_calls_.size() == 1
                                        ? init_mbarrier_calls_.back()
                                        : SeqStmt(init_mbarrier_calls_),
                                    Stmt()));
    }

    new_body.push_back(
        Evaluate(Call(DataType::Handle(), ptx_fence_barrier_init(), {})));
    new_body.push_back(Evaluate(
        Call(DataType::Handle(), builtin::tvm_storage_sync(),
             {StringImm(has_cluster_barrier_ ? "cluster" : "shared")})));
    new_body.push_back(block->body);

    block.CopyOnWrite()->body = SeqStmt(new_body);

    return StmtExprMutator::VisitStmt_(block.get());
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto load = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    auto buffer = load->buffer;
    if (buffer_remap_.count(buffer)) {
      auto new_buffer = buffer_remap_[load->buffer];
      return BufferLoad(new_buffer, load->indices);
    }
    return load;
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto store = Downcast<BufferStore>(StmtExprMutator::VisitStmt_(op));
    auto buffer = store->buffer;
    if (buffer_remap_.count(buffer)) {
      auto new_buffer = buffer_remap_[store->buffer];
      return BufferStore(new_buffer, store->value, store->indices);
    }
    return store;
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (iv->thread_tag == "threadIdx.x") {
        ICHECK(iv->dom->extent.as<IntImmNode>());
        thread_var_ = iv;
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  // This is a workaround for cpu backend,
  // we need to define a thread_var for the serial loop.
  IterVar thread_var_;
  Map<Var, Buffer> buffer_data_to_buffer_;
  Map<Buffer, Buffer> buffer_remap_;
  // Mapping from data Var of a Buffer to Buffer, for lookup
  std::unordered_map<Var, Buffer, ObjectPtrHash, ObjectPtrEqual> buffer_map_;
  // Disable shuffle elect for the warp specialized kernel
  bool disable_shuffle_elect_;
  bool warp_parallel_init_ = false;
  // Whether the block has a cluster barrier
  bool has_cluster_barrier_ = false;
};

PrimFunc LowerSharedBarrier(PrimFunc f, bool disable_shuffle_elect,
                            bool warp_parallel_init) {
  f.CopyOnWrite()->body = SharedBarrierRewriter::Rewrite(
      f->body, disable_shuffle_elect, warp_parallel_init);
  return f;
}

namespace transform {
using namespace tirx::transform;

tvm::transform::Pass LowerSharedBarrier() {
  auto pass_func = [=](PrimFunc f, const IRModule &m, PassContext ctx) {
    bool disable_shuffle_elect =
        ctx->GetConfig<Bool>(kDisableShuffleElect, Bool(false)).value();
    bool warp_parallel_init =
        ctx->GetConfig<Bool>(kBarrierInitWarpParallel, Bool(true)).value();
    return tl::LowerSharedBarrier(std::move(f), disable_shuffle_elect,
                                  warp_parallel_init);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.LowerSharedBarrier", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.LowerSharedBarrier",
                        LowerSharedBarrier);
}

} // namespace transform
} // namespace tl
} // namespace tvm
