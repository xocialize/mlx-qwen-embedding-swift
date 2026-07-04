import Foundation
import Testing
import MLXToolKit
import MLXServeCore

@testable import MLXQwenEmbedding

// Offline conformance: manifest, license, footprints, config Codable, formatting semantics,
// and the engine's admissibility over the catalog. Pure logic — no MLX kernels, no downloads.

private func engine(budgetBytes: UInt64) -> MLXServeEngine {
    let device = DeviceProfile(
        chipTier: .max,
        macOS: SemanticVersion(major: 26, minor: 0, patch: 0),
        backends: [.metalGPU],
        totalMemoryBytes: 16_000_000_000
    )
    return MLXServeEngine(device: device, governor: MemoryGovernor(budgetBytes: budgetBytes))
}

@Suite struct QwenEmbeddingManifestTests {

    @Test func manifestDeclaresApacheAndEmbedSurface() {
        let m = QwenEmbeddingPackage.manifest
        #expect(m.license.weightLicense == .apache2)
        #expect(m.license.portCodeLicense == .apache2)
        #expect(LicensePolicy.permissiveOnly.evaluate(m.license).isAdmitted)
        #expect(m.surfaces.contains { $0.name == "qwen3-embed" && $0.capability == .embed })
    }

    @Test func catalogIsTheKnownPublishedSet() {
        #expect(QwenEmbeddingModel.allPublished.count == 2)  // int8 + int4-DWQ
        #expect(QwenEmbeddingModel.allPublished.contains(.default))
        #expect(QwenEmbeddingModel.allPublished.allSatisfy { $0.weightsRepo != nil })
        // Default is the near-lossless tier; the 4-bit tier is the DWQ conversion.
        #expect(QwenEmbeddingModel.default.quant == .int8)
        #expect(QwenEmbeddingModel.default.weightsRepo
            == "mlx-community/Qwen3-Embedding-0.6B-8bit")
        #expect(QwenEmbeddingModel(quant: .int4).weightsRepo
            == "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ")
        // No published bf16 conversion → explicit-directory-only.
        #expect(QwenEmbeddingModel(quant: .bf16).weightsRepo == nil)
    }

    @Test func footprintSplitsResidentFromActivation() {
        for model in QwenEmbeddingModel.allPublished {
            #expect(model.residentBytes > model.onDiskBytes)  // floor > disk: materialized + overhead
            #expect(model.peakActivationBytes > 0)            // split declared, not baked into residency
            #expect(model.requirements.footprints.first?.residentBytes == model.residentBytes)
            #expect(model.requirements.footprints.first?.peakActivationBytes
                == model.peakActivationBytes)
        }
    }

    @Test func nativeDimensionMatchesHiddenSize() {
        // The contract's "nil dimensions = native" resolves to the config.json hidden_size.
        #expect(QwenEmbeddingModel.nativeDimension == 1024)
        #expect(QwenEmbeddingModel.maxSequenceTokens == 32768)
    }

    @Test func queryFormattingIsTheUpstreamInstructTemplate() {
        // Query-side texts get "Instruct: {task}\nQuery: {text}"; documents are verbatim.
        let q = QwenEmbeddingPackage.formattedTexts(
            ["find this"], inputType: .query, instruction: nil)
        #expect(q == ["Instruct: \(QwenEmbeddingPackage.defaultQueryInstruction)\nQuery: find this"])
        let custom = QwenEmbeddingPackage.formattedTexts(
            ["find this"], inputType: .query, instruction: "Retrieve memories")
        #expect(custom == ["Instruct: Retrieve memories\nQuery: find this"])
        // Documents NEVER take the instruction (asymmetric retrieval).
        let d = QwenEmbeddingPackage.formattedTexts(
            ["stored text"], inputType: .document, instruction: "Retrieve memories")
        #expect(d == ["stored text"])
    }

    @Test func configurationCodableRoundTripsPortableFieldsOnly() throws {
        var config = QwenEmbeddingConfiguration(
            model: QwenEmbeddingModel(quant: .int4),
            revision: "abc123")
        config.modelDirectory = URL(fileURLWithPath: "/Volumes/somewhere")
        config.modelsRootDirectory = URL(fileURLWithPath: "/Volumes/elsewhere")
        let decoded = try JSONDecoder().decode(
            QwenEmbeddingConfiguration.self,
            from: JSONEncoder().encode(config))
        #expect(decoded.model == config.model)
        #expect(decoded.revision == "abc123")
        // Environment-specific URLs are intentionally NOT portable.
        #expect(decoded.modelDirectory == nil)
        #expect(decoded.modelsRootDirectory == nil)
    }

    @Test func configurationHintsMatchSelectedVariant() {
        let config = QwenEmbeddingConfiguration(model: QwenEmbeddingModel(quant: .int4))
        #expect(config.quant == .int4)
        #expect(config.residentBytesHint == config.model.residentBytes)
        #expect(config.peakActivationBytesHint == config.model.peakActivationBytes)
    }
}

@Suite struct QwenEmbeddingAdmissibilityTests {

    @Test func allVariantsFitOnSmallBudget() async {
        // The whole catalog is sub-2.5 GB charged (floor + transient) — admissible even on a
        // tight co-residency budget (the companion runs this NEXT TO a 2.6 GB brain).
        let e = engine(budgetBytes: 4_000_000_000)
        for model in QwenEmbeddingModel.allPublished {
            let verdict = await e.admissibility(for: model.requirements)
            #expect(verdict.admissible, "\(model.displayName) should be admissible at 4 GB")
        }
    }
}
