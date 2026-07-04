import Foundation
import Testing
import MLXServeConformance
import MLXToolKit

@testable import MLXQwenEmbedding

// The engine's offline MAT-1..5 auto-materialization gate (engine ≥0.19.0) plus the
// package-specific declaration/probe/resolution behavior. No network, no weights — the
// satisfied configurations use tiny probe files in a temp dir.

/// A temp dir holding the `config.json` probe that makes an explicit-dir config read as
/// satisfied (the same cheap probe `missingWeightSources` uses).
private func satisfiedModelDir() throws -> (dir: URL, cleanup: () -> Void) {
    let base = FileManager.default.temporaryDirectory
        .appending(path: "qwen-embed-mat-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
    FileManager.default.createFile(
        atPath: base.appending(path: "config.json").path, contents: Data([0]))
    return (base, { try? FileManager.default.removeItem(at: base) })
}

@Suite struct QwenEmbeddingMaterializationTests {

    // MARK: - Engine MAT gate, per selectable tier (the declaration changes with the repo)

    @Test(arguments: QwenEmbeddingModel.allPublished)
    func matGatePassesEveryPublishedCheckpoint(model: QwenEmbeddingModel) throws {
        let (dir, cleanup) = try satisfiedModelDir()
        defer { cleanup() }
        let report = MaterializationConformance.check(
            freshConfiguration: QwenEmbeddingConfiguration(model: model),
            satisfiedConfiguration: QwenEmbeddingConfiguration(model: model, modelDirectory: dir))
        #expect(report.passed, "\(model.displayName):\n\(report.summary)")
    }

    // MARK: - Source declaration shape

    @Test func declaresOneCheckpointSourcePerConfig() {
        let sources = QwenEmbeddingConfiguration().weightSources
        #expect(sources.map(\.role) == ["checkpoint"])
        #expect(sources[0].repo == "mlx-community/Qwen3-Embedding-0.6B-8bit")
        // Quant is tiered by REPO, so the whole snapshot is fetched (no globs to exclude).
        #expect(sources[0].matching == nil)
        // The quant axis selects the repo (note the 4-bit tier is the DWQ conversion).
        let int4 = QwenEmbeddingConfiguration(model: QwenEmbeddingModel(quant: .int4))
        #expect(int4.weightSources[0].repo == "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ")
    }

    @Test func pinnedRevisionRidesTheSource() {
        let cfg = QwenEmbeddingConfiguration(revision: "abc123")
        #expect(cfg.weightSources[0].revision == "abc123")
        #expect(QwenEmbeddingConfiguration().weightSources[0].revision == nil)
    }

    @Test func unpublishedQuantDeclaresNothing() {
        // No published conversion ⇒ no repo ⇒ no declarable source; such a config is
        // explicit-directory-only (load() diagnoses the dir-less case).
        let cfg = QwenEmbeddingConfiguration(model: QwenEmbeddingModel(quant: .bf16))
        #expect(cfg.weightsRepo == nil)
        #expect(cfg.weightSources.isEmpty)
        #expect(cfg.missingWeightSources(storeRoot: nil).isEmpty)
    }

    // MARK: - Store-layout probe + resolution

    @Test func storeLayoutSatisfiesAndResolves() throws {
        let root = FileManager.default.temporaryDirectory
            .appending(path: "qwen-embed-store-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let cfg = QwenEmbeddingConfiguration()
        // Empty store: the checkpoint is missing.
        #expect(cfg.missingWeightSources(storeRoot: root).count == 1)
        // Populate the expected <root>/<org>/<name> layout.
        let repoDir = root.appending(path: "mlx-community/Qwen3-Embedding-0.6B-8bit")
        try FileManager.default.createDirectory(at: repoDir, withIntermediateDirectories: true)
        FileManager.default.createFile(
            atPath: repoDir.appending(path: "config.json").path, contents: Data([0]))
        #expect(cfg.missingWeightSources(storeRoot: root).isEmpty)
        // Resolution lands on the store layout.
        #expect(cfg.resolvedModelDirectory(storeRoot: root)?.path == repoDir.path)
        // A sibling quant is a DIFFERENT repo dir — still missing.
        let int4 = QwenEmbeddingConfiguration(model: QwenEmbeddingModel(quant: .int4))
        #expect(int4.missingWeightSources(storeRoot: root).count == 1)
    }

    @Test func explicitDirectoryWinsOverStore() throws {
        let (dir, cleanup) = try satisfiedModelDir()
        defer { cleanup() }
        var cfg = QwenEmbeddingConfiguration()
        cfg.modelDirectory = dir
        // Satisfied by the explicit path even with no store at all (MAT-5 semantics).
        #expect(cfg.missingWeightSources(storeRoot: nil).isEmpty)
        // And resolution prefers it over any store layout.
        let root = URL(fileURLWithPath: "/tmp/some-store")
        #expect(cfg.resolvedModelDirectory(storeRoot: root) == dir)
    }

    @Test func prewarmResolvesTheStoreLayout() {
        // Nil dir + stamped store ⇒ prewarm targets the resolved store layout, so downloaded
        // weights prewarm from the second cold launch on (paths may not exist on a true first
        // run — the prewarmer is best-effort and skips them).
        let root = URL(fileURLWithPath: "/tmp/some-store")
        var cfg = QwenEmbeddingConfiguration()
        cfg.modelsRootDirectory = root
        #expect(cfg.prewarmPaths.map(\.path)
            == [root.appending(path: "mlx-community/Qwen3-Embedding-0.6B-8bit").path])
        // Explicit directory still wins.
        cfg.modelDirectory = URL(fileURLWithPath: "/Volumes/DEV_ARCHIVE/models/qwen-embed")
        #expect(cfg.prewarmPaths == [URL(fileURLWithPath: "/Volumes/DEV_ARCHIVE/models/qwen-embed")])
        // Nothing to prewarm without a directory or a store.
        #expect(QwenEmbeddingConfiguration().prewarmPaths.isEmpty)
    }
}
