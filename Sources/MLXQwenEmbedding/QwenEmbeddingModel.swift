import Foundation
import MLXToolKit

/// A concrete Qwen3-Embedding checkpoint (one size — 0.6B — on a quant axis). Repo ids follow
/// the published mlx-community conversions; note the 4-bit tier is the **DWQ** conversion
/// (distillation-calibrated), not a plain 4-bit.
///
/// Geometry (from the published config.json, verified 2026-07-04): `model_type = qwen3`,
/// 28 layers, hidden 1024, 16 heads / 8 KV heads, head_dim 128, vocab 151669,
/// `max_position_embeddings` 32768, `eos_token_id` 151643. The **native embedding width is the
/// hidden size (1024)**; smaller widths are Matryoshka truncations of the same vector
/// (truncate → re-normalize), not separate checkpoints.
public struct QwenEmbeddingModel: Sendable, Codable, Equatable, Hashable {
    public var quant: Quant

    public init(quant: Quant = .int8) {
        self.quant = quant
    }

    /// Default: **int8** — embeddings are quality-sensitive and the whole checkpoint is a
    /// rounding error next to any co-resident LLM (633 MB on disk), so the near-lossless tier
    /// is the right default; int4-DWQ is the budget tier.
    public static let `default` = QwenEmbeddingModel(quant: .int8)

    /// The model's native embedding width (= hidden size). `EmbedRequest.dimensions == nil`
    /// produces this; Matryoshka truncation accepts 1...this.
    public static let nativeDimension = 1024

    /// The documented context envelope the declared activation footprint is sized for. The
    /// first consumer embeds session summaries / rolling windows (not raw transcripts), so 4k
    /// tokens is a generous working chunk — far below the 32k `max_position_embeddings`.
    /// Longer texts still run; they just exceed the declared transient (the reactive
    /// phys-footprint governor covers overflow).
    public static let contextEnvelopeTokens = 4096

    /// Hard input cap per text (`max_position_embeddings`). `run()` truncates beyond this,
    /// preserving the final EOS position the pooling reads.
    public static let maxSequenceTokens = 32768

    public var displayName: String {
        "Qwen3-Embedding · 0.6B (\(quant.rawValue))"
    }

    /// HF `mlx-community` repo id. `nil` when the quant has no published conversion.
    public var weightsRepo: String? {
        switch quant {
        case .int8: return "mlx-community/Qwen3-Embedding-0.6B-8bit"
        case .int4: return "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ"
        default: return nil
        }
    }

    /// On-disk safetensors size (HF header sums, measured 2026-07-04).
    public var onDiskBytes: UInt64 {
        switch quant {
        case .int8: return 633_152_041
        case .int4: return 335_296_756
        default: return UInt64(0.6 * 1_000_000_000 * 2.0)  // bf16-class estimate, unpublished
        }
    }

    /// The persistent floor — what stays resident while loaded. MEASURED via
    /// `RunQwenEmbedding --mem-bench` (post-warmup + clearCache phys_footprint, the governor's
    /// basis): int8 floor **0.87 GB** (2026-07-04). int4-DWQ substitutes its smaller weights
    /// under the same measured overhead — re-measure when a consumer validates that tier.
    public var residentBytes: UInt64 {
        switch quant {
        case .int8: return 1_000_000_000  // measured floor 0.87 GB + headroom
        default: return 700_000_000       // est: measured overhead + 0.34 GB weights — re-measure
        }
    }

    /// The transient activation peak at the documented 4k-token envelope. MEASURED via
    /// `RunQwenEmbedding --mem-bench`: int8 **1.02 GB** over the floor (2026-07-04). No KV
    /// cache — a single full-sequence forward, so the transient is attention/MLP scratch that
    /// scales with sequence length and is shared across quants (activations don't quantize).
    public var peakActivationBytes: UInt64 {
        1_300_000_000  // measured 1.02 GB @4k envelope + headroom
    }

    /// Cost-to-run footprint for the Model Manager (C10): weights floor + split-out transient.
    public var footprint: QuantFootprint {
        QuantFootprint(quant: quant,
                       residentBytes: residentBytes,
                       peakActivationBytes: peakActivationBytes)
    }

    /// The C10 requirements for this exact checkpoint.
    public var requirements: RequirementsManifest {
        RequirementsManifest(
            footprints: [footprint],
            requiredBackends: [.metalGPU],
            os: OSRequirement(minMacOS: SemanticVersion(major: 26, minor: 0, patch: 0)),
            chipFloor: nil
        )
    }

    /// Every checkpoint published on mlx-community (the catalog / admissibility markers).
    /// (`-mxfp8` also exists upstream but is out-of-grammar for `Quant` → uncataloged.)
    public static let allPublished: [QwenEmbeddingModel] = [
        QwenEmbeddingModel(quant: .int8),
        QwenEmbeddingModel(quant: .int4),
    ]
}
