import Foundation

struct WorkerEvent {
    let type: String
    let raw: [String: Any]

    var text: String { raw["text"] as? String ?? "" }
    var translation: String { raw["translation"] as? String ?? "" }
    var message: String { raw["message"] as? String ?? "" }
    var level: String { raw["level"] as? String ?? "info" }
    var utteranceId: Int { raw["utterance_id"] as? Int ?? 0 }
    var isFinal: Bool { raw["is_final"] as? Bool ?? false }
    var speaking: Bool { raw["speaking"] as? Bool ?? false }
    var latencyMs: Int { raw["latency_ms"] as? Int ?? 0 }
    var translateInstalled: Bool? { raw["translate_installed"] as? Bool }
    var translateEnabled: Bool? { raw["translate_enabled"] as? Bool }
    var sttModel: String? { raw["stt_model"] as? String }
    var translateModel: String? { raw["translate_model"] as? String }
    var installedSttModels: [String]? { raw["installed_stt_models"] as? [String] }
    var installedTranslateModels: [String]? { raw["installed_translate_models"] as? [String] }
    var language: String? { raw["language"] as? String }
    var targetLanguage: String? { raw["target_language"] as? String }
    var profile: String? { raw["profile"] as? String }
    var segmentationMode: String? { raw["segmentation_mode"] as? String }
}

/// Manages the local Python MLX worker process and framed stdin/stdout IPC.
final class WorkerBridge: @unchecked Sendable {
    private static let msgPCM: UInt8 = 0x01
    private static let msgCTRL: UInt8 = 0x02

    private var process: Process?
    private var stdinHandle: FileHandle?
    private var stdoutPipe: Pipe?
    private var stderrPipe: Pipe?

    private let writeQueue = DispatchQueue(label: "com.ghostsub.app.workerWrite", qos: .userInteractive)
    private var stdoutBuffer = Data()
    private var isStopping = false

    var onEvent: ((WorkerEvent) -> Void)?
    var onTerminated: ((Int32) -> Void)?

    private func resolveProjectRoot() -> URL {
        if let envRoot = ProcessInfo.processInfo.environment["GHOSTSUB_ROOT"], !envRoot.isEmpty {
            return URL(fileURLWithPath: envRoot)
        }
        // When launched from <repo>/build/GhostSub.app
        let bundleURL = Bundle.main.bundleURL
        let candidate = bundleURL.deletingLastPathComponent().deletingLastPathComponent()
        let venvPy = candidate.appendingPathComponent(".venv/bin/python")
        if FileManager.default.isExecutableFile(atPath: venvPy.path) {
            return candidate
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Coding/GhostSub")
    }

    func start(
        language: String,
        targetLanguage: String,
        sttModel: String,
        translateModel: String,
        translateEnabled: Bool,
        profile: String = "standard",
        segmentationMode: String = "sentence"
    ) {
        stop()
        isStopping = false

        let root = resolveProjectRoot()
        let pythonURL = root.appendingPathComponent(".venv/bin/python")
        guard FileManager.default.isExecutableFile(atPath: pythonURL.path) else {
            DispatchQueue.main.async {
                self.onEvent?(WorkerEvent(type: "status", raw: [
                    "level": "error",
                    "message": "Python 가상환경을 찾을 수 없습니다: \(pythonURL.path)",
                ]))
            }
            return
        }

        let proc = Process()
        proc.executableURL = pythonURL
        proc.currentDirectoryURL = root
        var args = [
            "-u", "-m", "engine.worker",
            "--stt-model", sttModel,
            "--translate-model", translateModel,
            "--language", language,
            "--target-language", targetLanguage,
            "--profile", profile,
            "--segmentation-mode", segmentationMode,
        ]
        if !translateEnabled {
            args.append("--no-translate")
        }
        proc.arguments = args

        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        if env["AI_MODELS_DIR"] == nil {
            env["AI_MODELS_DIR"] = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Models").path
        }
        proc.environment = env

        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        self.stdinHandle = inPipe.fileHandleForWriting
        self.stdoutPipe = outPipe
        self.stderrPipe = errPipe
        self.stdoutBuffer.removeAll(keepingCapacity: true)

        outPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            if data.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            self?.consumeStdout(data)
        }

        errPipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            if data.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            if let text = String(data: data, encoding: .utf8), !text.isEmpty {
                fputs("[worker stderr] \(text)", stderr)
            }
        }

        proc.terminationHandler = { [weak self] p in
            guard let self else { return }
            let code = p.terminationStatus
            if !self.isStopping {
                DispatchQueue.main.async {
                    self.onTerminated?(code)
                }
            }
        }

        do {
            try proc.run()
            self.process = proc
        } catch {
            DispatchQueue.main.async {
                self.onEvent?(WorkerEvent(type: "status", raw: [
                    "level": "error",
                    "message": "MLX 워커 실행 실패: \(error.localizedDescription)",
                ]))
            }
        }
    }

    func sendPCM(_ samples: [Float]) {
        guard !samples.isEmpty else { return }
        writeQueue.async { [weak self] in
            guard let self, let handle = self.stdinHandle, !self.isStopping else { return }
            let byteCount = samples.count * MemoryLayout<Float>.size
            var header = Data(capacity: 5 + byteCount)
            header.append(Self.msgPCM)
            var lenLE = UInt32(byteCount).littleEndian
            withUnsafeBytes(of: &lenLE) { header.append(contentsOf: $0) }
            samples.withUnsafeBytes { header.append(contentsOf: $0) }
            do {
                try handle.write(contentsOf: header)
            } catch {
                // Pipe closed during shutdown
            }
        }
    }

    func sendControl(_ payload: [String: Any]) {
        guard let jsonData = try? JSONSerialization.data(withJSONObject: payload, options: []) else { return }
        writeQueue.async { [weak self] in
            guard let self, let handle = self.stdinHandle, !self.isStopping else { return }
            var frame = Data(capacity: 5 + jsonData.count)
            frame.append(Self.msgCTRL)
            var lenLE = UInt32(jsonData.count).littleEndian
            withUnsafeBytes(of: &lenLE) { frame.append(contentsOf: $0) }
            frame.append(jsonData)
            do {
                try handle.write(contentsOf: frame)
            } catch {
                // Ignore during shutdown
            }
        }
    }

    func stop() {
        isStopping = true
        if let handle = stdinHandle {
            if let quitData = try? JSONSerialization.data(withJSONObject: ["cmd": "quit"], options: []) {
                var frame = Data(capacity: 5 + quitData.count)
                frame.append(Self.msgCTRL)
                var lenLE = UInt32(quitData.count).littleEndian
                withUnsafeBytes(of: &lenLE) { frame.append(contentsOf: $0) }
                frame.append(quitData)
                try? handle.write(contentsOf: frame)
            }
            try? handle.close()
        }
        stdinHandle = nil
        stdoutPipe?.fileHandleForReading.readabilityHandler = nil
        stderrPipe?.fileHandleForReading.readabilityHandler = nil
        stdoutPipe = nil
        stderrPipe = nil

        if let proc = process, proc.isRunning {
            proc.terminate()
        }
        process = nil
    }

    private func consumeStdout(_ chunk: Data) {
        stdoutBuffer.append(chunk)
        let newline = UInt8(ascii: "\n")
        while let range = stdoutBuffer.firstRange(of: Data([newline])) {
            let lineData = stdoutBuffer.subdata(in: 0..<range.lowerBound)
            stdoutBuffer.removeSubrange(0..<range.upperBound)
            guard !lineData.isEmpty,
                  let obj = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any],
                  let type = obj["type"] as? String else {
                continue
            }
            let event = WorkerEvent(type: type, raw: obj)
            DispatchQueue.main.async { [weak self] in
                self?.onEvent?(event)
            }
        }
    }
}
