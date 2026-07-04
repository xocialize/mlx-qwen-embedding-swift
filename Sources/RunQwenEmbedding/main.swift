// RunQwenEmbedding — live gates for the Qwen3-Embedding `embed` package (GPU inference runs
// here, not in the SPM test product, whose metallib is unreliable — the fleet CLI-gate
// convention).
//
//   swift run -c release RunQwenEmbedding --smoke [modelDir]
//       load + one asymmetric round trip: 2 queries × 4 documents, print the cosine matrix
//       and check each query ranks its own document first.
//   swift run -c release RunQwenEmbedding --dump <out.json> [modelDir]
//       embed the FIXED parity fixtures (must match the Python oracle's make_goldens.py —
//       same raw texts, same roles) and write vectors + token ids as JSON; a Python compare
//       script gates cosine ≥ 0.99 per vector vs the sentence-transformers/transformers
//       reference goldens (.npy) AND tokenizer id equality.
//   swift run -c release RunQwenEmbedding --mem-bench [modelDir]
//       split-footprint measurement: resident floor (post-warmup + clearCache) + activation
//       peak at the 4k-token documented envelope, via phys_footprint (the governor's basis) —
//       feeds QwenEmbeddingModel.residentBytes/peakActivationBytes.
//
//   Default modelDir: /Volumes/DEV_ARCHIVE/models/mlx-community/Qwen3-Embedding-0.6B-8bit
//   (materialize it first, e.g. `hf download mlx-community/Qwen3-Embedding-0.6B-8bit`).

import Foundation
import MLX
import MLXToolKit
import MLXServeCore
import MLXQwenEmbedding

let defaultModelDir = "/Volumes/DEV_ARCHIVE/models/mlx-community/Qwen3-Embedding-0.6B-8bit"

// MARK: - Parity fixtures — MUST match embed-oracle/make_goldens.py verbatim.

let fixtureQueries = [
    "What is the capital of China?",
    "Explain gravity",
    "birthday plans we discussed for mom",
    "how do I run the validation harness",
]
let fixtureDocuments = [
    "The capital of China is Beijing.",
    "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun.",
    "We talked about taking mom to the coast for her 70th birthday in September, renting a beach house with the whole family.",
    "To validate a package, open the area test app, pick the model, then run register, prepare, and run with a sample request while watching the timing panel.",
]
let fixtureCustomTask =
    "Retrieve memories from an assistant's long-term store that are relevant to the query"

func gbOf(_ b: UInt64) -> Double { Double(b) / 1_000_000_000.0 }

/// OS `phys_footprint` via `task_info(TASK_VM_INFO)` — the MemoryGovernor's basis.
func physFootprintBytes() -> UInt64 {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
        MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? UInt64(info.phys_footprint) : 0
}

/// Background phys high-water sampler (the peak is a transient inside the forward).
final class PhysSampler: @unchecked Sendable {
    private let lock = NSLock()
    private var _max: UInt64 = 0
    private var _running = false
    func start() {
        lock.lock(); _running = true; lock.unlock()
        let t = Thread { [weak self] in
            while self?.running == true {
                self?.observe(physFootprintBytes())
                Thread.sleep(forTimeInterval: 0.025)
            }
        }
        t.stackSize = 1 << 20
        t.start()
    }
    var running: Bool { lock.lock(); defer { lock.unlock() }; return _running }
    func observe(_ p: UInt64) { lock.lock(); if p > _max { _max = p }; lock.unlock() }
    func resetMax() { lock.lock(); _max = physFootprintBytes(); lock.unlock() }
    func maxBytes() -> UInt64 { lock.lock(); defer { lock.unlock() }; return _max }
    func stop() { lock.lock(); _running = false; lock.unlock() }
}

/// Page weight files into the OS cache first — outside the engine there's no WeightPrewarmer.
func prewarmFiles(in directory: URL) {
    let files = ((try? FileManager.default.contentsOfDirectory(
        at: directory, includingPropertiesForKeys: nil)) ?? [])
        .filter { $0.pathExtension == "safetensors" }
    for p in files {
        guard let fh = try? FileHandle(forReadingFrom: p) else { continue }
        defer { try? fh.close() }
        var done = false
        while !done {
            autoreleasepool {
                guard let chunk = try? fh.read(upToCount: 64 << 20), !chunk.isEmpty else {
                    done = true
                    return
                }
                _ = chunk.count
            }
        }
    }
}

@InferenceActor
func loadedPackage(modelDir: String) async throws -> QwenEmbeddingPackage {
    let cfg = QwenEmbeddingConfiguration(modelDirectory: URL(fileURLWithPath: modelDir))
    prewarmFiles(in: URL(fileURLWithPath: modelDir))
    let pkg = QwenEmbeddingPackage(configuration: cfg)
    let t0 = Date()
    try await pkg.load()
    print(String(format: "[load] %.1fs", Date().timeIntervalSince(t0)))
    return pkg
}

func cosine(_ a: [Float], _ b: [Float]) -> Float {
    zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }  // vectors are L2-normalized
}

@InferenceActor
func smoke(modelDir: String) async throws {
    let pkg = try await loadedPackage(modelDir: modelDir)
    let r0 = Date()
    let q = try await pkg.run(EmbedRequest(texts: Array(fixtureQueries.prefix(2)),
                                           inputType: .query)) as! EmbedResponse
    let d = try await pkg.run(EmbedRequest(texts: fixtureDocuments)) as! EmbedResponse
    print(String(format: "[smoke] run %.1fs · dim %d · normalized %@",
                 Date().timeIntervalSince(r0), q.dimension, "\(q.normalized)"))
    var pass = true
    for (qi, qv) in q.vectors.enumerated() {
        let scores = d.vectors.map { cosine(qv, $0) }
        let best = scores.firstIndex(of: scores.max()!)!
        let row = scores.map { String(format: "%.4f", $0) }.joined(separator: "  ")
        print("[smoke] q\(qi) → [\(row)]  best=d\(best)")
        if best != qi { pass = false }
    }
    // Norm sanity: a unit vector's self-dot is 1.
    let selfDot = cosine(q.vectors[0], q.vectors[0])
    if abs(selfDot - 1.0) > 1e-3 { pass = false; print("[smoke] BAD norm: \(selfDot)") }
    await pkg.unload()
    print(pass ? "[smoke] PASS ✅" : "[smoke] FAIL ❌ (ranking or norm)")
}

struct RoleDump: Codable {
    var vectors: [[Float]]
    var tokenIds: [[Int]]
}

@InferenceActor
func dump(outPath: String, modelDir: String) async throws {
    let pkg = try await loadedPackage(modelDir: modelDir)

    // role → (raw texts, inputType, instruction, dimensions). Mirrors make_goldens.py:
    //   query_default    queries as .query, model-default instruction
    //   query_custom     queries as .query, custom instruction
    //   query_noinstruct queries embedded verbatim (= .document of the query strings)
    //   document         documents as .document
    //   document_m256    documents as .document, Matryoshka dimensions=256
    var out: [String: RoleDump] = [:]
    func role(_ name: String, texts: [String], inputType: EmbedRequest.InputType,
              instruction: String? = nil, dimensions: Int? = nil) async throws {
        let resp = try await pkg.run(EmbedRequest(
            texts: texts, inputType: inputType, instruction: instruction,
            dimensions: dimensions)) as! EmbedResponse
        let ids = try await pkg.tokenIds(texts: texts, inputType: inputType,
                                         instruction: instruction)
        out[name] = RoleDump(vectors: resp.vectors, tokenIds: ids)
        print("[dump] \(name): \(resp.vectors.count) × \(resp.dimension)")
    }
    try await role("query_default", texts: fixtureQueries, inputType: .query)
    try await role("query_custom", texts: fixtureQueries, inputType: .query,
                   instruction: fixtureCustomTask)
    try await role("query_noinstruct", texts: fixtureQueries, inputType: .document)
    try await role("document", texts: fixtureDocuments, inputType: .document)
    try await role("document_m256", texts: fixtureDocuments, inputType: .document,
                   dimensions: 256)
    await pkg.unload()

    let data = try JSONEncoder().encode(out)
    try data.write(to: URL(fileURLWithPath: outPath))
    print("[dump] wrote \(outPath)")
}

@InferenceActor
func memBench(modelDir: String) async throws {
    print("[mem-bench] \(QwenEmbeddingModel.default.displayName) · envelope "
        + "\(QwenEmbeddingModel.contextEnvelopeTokens) tokens")
    let sampler = PhysSampler(); sampler.start()
    let pkg = try await loadedPackage(modelDir: modelDir)
    print(String(format: "[mem-bench] phys-after-load=%.2f GB", gbOf(physFootprintBytes())))

    // Warmup (kernel compile; excluded from the peak), then the floor.
    _ = try await pkg.run(EmbedRequest(texts: ["warmup"]))
    Memory.clearCache()
    let floor = physFootprintBytes()
    print(String(format: "[mem-bench] resident floor (post-warmup + clearCache): %.2f GB", gbOf(floor)))

    // Envelope run: one ~4k-token document (the summary-embedding shape).
    let longDoc = String(
        repeating: "The assistant summarized the session: plans, decisions, and follow-ups "
            + "were recorded with dates, names, and unresolved questions for later recall. ",
        count: 160)  // ≈ 4k tokens
    sampler.resetMax()
    let r0 = Date()
    let resp = try await pkg.run(EmbedRequest(texts: [longDoc])) as! EmbedResponse
    let peak = sampler.maxBytes(); sampler.stop()
    let activation = peak > floor ? peak - floor : 0
    print(String(format: "[mem-bench] run %.1fs · dim %d", Date().timeIntervalSince(r0), resp.dimension))
    print(String(format: "[mem-bench] SPLIT floor=%.2f GB  peak=%.2f GB  act=%.2f GB",
                 gbOf(floor), gbOf(peak), gbOf(activation)))
    print(String(format: "[mem-bench] DECLARE → residentBytes ≈ %llu  peakActivationBytes ≈ %llu (+headroom)",
                 floor, activation))
    await pkg.unload()
}

/// The E3 harness gate: drive the REAL engine path — `useModelStore` → `register` (license
/// gate + eligibility + footprint charge) → `prepare` (timed admission + load, resolving the
/// dir-less config against the store layout) → `run(EmbedRequest)` → `evict`. The config is
/// deliberately dir-less so this exercises the v0.19.0 store resolution live (weights already
/// materialized in the store ⇒ no download).
@MainActor
func engineE2E(storeRoot: String) async throws {
    var pass = true
    func check(_ name: String, _ ok: Bool, _ detail: String = "") {
        print("  \(ok ? "PASS" : "FAIL")  \(name)  \(detail)")
        if !ok { pass = false }
    }

    let engine = MLXServeEngine()
    await engine.useModelStore(ModelStore(root: URL(fileURLWithPath: storeRoot)))
    let id = try await engine.register(
        QwenEmbeddingPackage.registration,
        configuration: QwenEmbeddingConfiguration())
    print("[engine-e2e] registered \(id) → default for .embed: "
        + "\(String(describing: await engine.defaultPackage(for: .embed)))")

    let t0 = Date()
    _ = try await engine.prepare(.embed)
    print(String(format: "[engine-e2e] prepare %.1fs", Date().timeIntervalSince(t0)))

    // 1) Batch documents: order-preserving, L2-normalized, 1024-d.
    let batch = try await engine.run(EmbedRequest(texts: fixtureDocuments)) as! EmbedResponse
    check("dimension 1024", batch.dimension == 1024 && batch.vectors.allSatisfy { $0.count == 1024 })
    check("normalized flag + unit norms", batch.normalized
        && batch.vectors.allSatisfy { abs(cosine($0, $0) - 1.0) < 1e-3 })
    check("modelID provenance", batch.modelID == "mlx-community/Qwen3-Embedding-0.6B-8bit",
          batch.modelID)
    // Order preservation: each batch vector must equal its single-text embedding.
    for (i, doc) in fixtureDocuments.enumerated() {
        let single = try await engine.run(EmbedRequest(texts: [doc])) as! EmbedResponse
        let c = cosine(batch.vectors[i], single.vectors[0])
        check("order-preserving [\(i)]", c > 0.9999, String(format: "%.6f", c))
    }

    // 2) Asymmetry: the SAME text embedded query-side vs document-side must differ
    //    (instruction applied on the query side only).
    let probe = fixtureQueries[0]
    let asQuery = try await engine.run(EmbedRequest(texts: [probe], inputType: .query)) as! EmbedResponse
    let asDoc = try await engine.run(EmbedRequest(texts: [probe])) as! EmbedResponse
    let asymCos = cosine(asQuery.vectors[0], asDoc.vectors[0])
    check("query vs document asymmetry", asymCos < 0.97, String(format: "cos %.4f", asymCos))

    // 3) Matryoshka through the engine: 256-d, still unit-norm.
    let m = try await engine.run(EmbedRequest(texts: [probe], dimensions: 256)) as! EmbedResponse
    check("matryoshka 256", m.dimension == 256 && m.vectors[0].count == 256
        && abs(cosine(m.vectors[0], m.vectors[0]) - 1.0) < 1e-3)

    await engine.evict(.embed)
    print(pass ? "[engine-e2e] PASS ✅" : "[engine-e2e] FAIL ❌")
    if !pass { exit(1) }
}

let args = CommandLine.arguments
let positional = args.dropFirst().filter { !$0.hasPrefix("--") }

if args.contains("--engine-e2e") {
    try await engineE2E(storeRoot: positional.first ?? "/Volumes/DEV_ARCHIVE/models")
} else if args.contains("--mem-bench") {
    try await memBench(modelDir: positional.first ?? defaultModelDir)
} else if args.contains("--smoke") {
    try await smoke(modelDir: positional.first ?? defaultModelDir)
} else if args.contains("--dump") {
    guard let out = positional.first else {
        print("usage: RunQwenEmbedding --dump <out.json> [modelDir]"); exit(2)
    }
    try await dump(outPath: out, modelDir: positional.count > 1 ? positional[1] : defaultModelDir)
} else {
    print("usage: RunQwenEmbedding --smoke | --dump <out.json> | --mem-bench  [modelDir]")
    print("  default modelDir: \(defaultModelDir)")
}
