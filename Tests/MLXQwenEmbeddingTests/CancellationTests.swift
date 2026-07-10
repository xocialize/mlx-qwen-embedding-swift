// CancellationTests.swift — Qwen embedding through the engine's CAN gate (offline, no MLX
// kernels). CAN-1/2 drive the real run() pre-cancelled (the entry checkpoint fires before
// notLoaded validation or weights). CAN-3 is the document of record for the checkpoint
// cadence: each text in a batch is one single-sequence forward, and the embed loop checks
// `try Task.checkCancellation()` once per text — a big batch is seconds-to-minutes, so the
// per-text checkpoint is declared rather than leaning on a sub-second exemption.

import Foundation
import MLXServeConformance
import MLXToolKit
import Testing

@testable import MLXQwenEmbedding

@Suite struct QwenEmbeddingCancellationTests {

    // MARK: - CAN-1 / CAN-2 — pre-cancelled run() propagation + classification

    @Test func canGatePreCancelledRun() async {
        // Stub config; construction is cheap (C13) and the entry checkpoint throws before
        // validation or weights are touched, so this is offline-safe.
        let package = QwenEmbeddingPackage(configuration: QwenEmbeddingConfiguration())
        let report = await CancellationConformance.checkRun(
            package: package,
            request: EmbedRequest(texts: ["probe"]))
        #expect(report.passed, "\(report.summary)")
    }

    // MARK: - CAN-3 — checkpoint-cadence declaration (the document of record)

    @Test func canCadenceDeclaration() {
        // embed is not a long-run capability and the declared peak activation (~1 GB on the
        // 0.6B forward) stays under the 2 GB threshold — long runs are NOT implied by the
        // manifest. The cadence is declared anyway because a BATCH of texts loops per text
        // (seconds-to-minutes for a large batch), and the loop really checkpoints.
        #expect(!CancellationConformance.longRunImplied(by: QwenEmbeddingPackage.manifest))

        let report = CancellationConformance.checkCadence(
            manifest: QwenEmbeddingPackage.manifest,
            posture: .cadence([
                // Per text: `try Task.checkCancellation()` at the top of the per-text forward
                // loop (QwenEmbeddingPackage.embed(container:texts:dimensions:), inside
                // container.perform) — each text is one chunk of the batch.
                .init(phase: .encode, unit: .chunk),
            ]))
        #expect(report.passed, "\(report.summary)")
    }
}
