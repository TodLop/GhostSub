import Accelerate
import CoreAudio
import Foundation
import Synchronization

/// Lock-free single-producer single-consumer Float32 ring buffer for real-time audio callbacks.
final class LockFreeRingBuffer: @unchecked Sendable {
    private let capacity: Int
    private let mask: Int
    private let storage: UnsafeMutablePointer<Float>
    private let writeIndex = Atomic<Int>(0)
    private let readIndex = Atomic<Int>(0)

    init(powerOfTwoCapacity: Int = 262_144) {
        precondition(powerOfTwoCapacity > 0 && (powerOfTwoCapacity & (powerOfTwoCapacity - 1)) == 0)
        self.capacity = powerOfTwoCapacity
        self.mask = powerOfTwoCapacity - 1
        self.storage = UnsafeMutablePointer<Float>.allocate(capacity: powerOfTwoCapacity)
        self.storage.initialize(repeating: 0, count: powerOfTwoCapacity)
    }

    deinit {
        storage.deallocate()
    }

    /// Real-time safe write (no locks, no allocations). Drops oldest space if full.
    func pushMono(_ sample: Float) {
        let w = writeIndex.load(ordering: .relaxed)
        let r = readIndex.load(ordering: .acquiring)
        if (w &- r) >= capacity {
            return
        }
        storage[w & mask] = sample
        writeIndex.store(w &+ 1, ordering: .releasing)
    }

    func pop(into dest: inout [Float], maxCount: Int) -> Int {
        let r = readIndex.load(ordering: .relaxed)
        let w = writeIndex.load(ordering: .acquiring)
        let avail = w &- r
        if avail <= 0 { return 0 }
        let count = min(avail, maxCount)
        if dest.count < count {
            dest = [Float](repeating: 0, count: count)
        }
        for i in 0..<count {
            dest[i] = storage[(r &+ i) & mask]
        }
        readIndex.store(r &+ count, ordering: .releasing)
        return count
    }

    func clear() {
        let w = writeIndex.load(ordering: .acquiring)
        readIndex.store(w, ordering: .releasing)
    }
}

/// Captures macOS system audio natively via Core Audio Process Tap (no BlackHole required)
/// and delivers 16 kHz mono Float32 PCM chunks.
final class AudioTapCapture: @unchecked Sendable {
    private var tapID: AudioObjectID = AudioObjectID(kAudioObjectUnknown)
    private var aggregateDeviceID: AudioObjectID = AudioObjectID(kAudioObjectUnknown)
    private var ioProcID: AudioDeviceIOProcID?
    private var isRunning = false

    private let ringBuffer = LockFreeRingBuffer(powerOfTwoCapacity: 262_144)
    private let drainQueue = DispatchQueue(label: "com.ghostsub.app.audioDrain", qos: .userInteractive)
    private var drainTimer: DispatchSourceTimer?

    private var sourceSampleRate: Double = 48_000.0
    private var sourceChannels: Int = 2
    private var sourceIsNonInterleaved: Bool = false

    // Continuous linear resampler state (owned exclusively by drainQueue)
    private var resampleCarry: [Float] = []
    private var resamplePhase: Double = 0.0
    private var scratchRead: [Float] = [Float](repeating: 0, count: 8192)
    private var zeroSecondsAccum: Double = 0.0
    private var warnedSilence = false

    var onPCM16k: (([Float]) -> Void)?
    var onError: ((String) -> Void)?
    var onSilencePermissionHint: (() -> Void)?

    func start() {
        guard !isRunning else { return }

        // Global system audio tap (excludes nothing; GhostSub outputs no audio)
        let tapDesc = CATapDescription(stereoGlobalTapButExcludeProcesses: [])
        tapDesc.name = "GhostSubSystemTap"
        tapDesc.isPrivate = true
        tapDesc.muteBehavior = .unmuted

        var status = AudioHardwareCreateProcessTap(tapDesc, &tapID)
        guard status == noErr, tapID != AudioObjectID(kAudioObjectUnknown) else {
            onError?("시스템 오디오 탭 생성 실패 (OSStatus \(status))")
            return
        }

        // Read actual stream format from the tap
        var asbd = AudioStreamBasicDescription()
        var propSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        var propAddress = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        if AudioObjectGetPropertyData(tapID, &propAddress, 0, nil, &propSize, &asbd) == noErr,
           asbd.mSampleRate > 0 {
            sourceSampleRate = asbd.mSampleRate
            sourceChannels = max(1, Int(asbd.mChannelsPerFrame))
            sourceIsNonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0
        }

        let tapUID = tapDesc.uuid.uuidString
        let aggUID = "com.ghostsub.app.agg.\(UUID().uuidString)"
        let aggDesc: [String: Any] = [
            kAudioAggregateDeviceNameKey: "GhostSubAggregate",
            kAudioAggregateDeviceUIDKey: aggUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceTapListKey: [
                [
                    kAudioSubTapUIDKey: tapUID,
                    kAudioSubTapDriftCompensationKey: true,
                ]
            ],
        ]

        status = AudioHardwareCreateAggregateDevice(aggDesc as CFDictionary, &aggregateDeviceID)
        guard status == noErr, aggregateDeviceID != AudioObjectID(kAudioObjectUnknown) else {
            cleanup()
            onError?("오디오 집계 장치 생성 실패 (OSStatus \(status))")
            return
        }

        let ioProc: AudioDeviceIOProc = { _, _, inInputData, _, _, _, inClientData -> OSStatus in
            guard let client = inClientData else { return noErr }
            let capture = Unmanaged<AudioTapCapture>.fromOpaque(client).takeUnretainedValue()
            capture.handleRealTimeInput(inInputData)
            return noErr
        }

        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        status = AudioDeviceCreateIOProcID(aggregateDeviceID, ioProc, selfPtr, &ioProcID)
        guard status == noErr, let procID = ioProcID else {
            cleanup()
            onError?("오디오 IOProc 등록 실패 (OSStatus \(status))")
            return
        }

        ringBuffer.clear()
        resampleCarry.removeAll(keepingCapacity: true)
        resamplePhase = 0.0
        zeroSecondsAccum = 0.0
        warnedSilence = false

        status = AudioDeviceStart(aggregateDeviceID, procID)
        guard status == noErr else {
            cleanup()
            onError?("오디오 캡처 시작 실패 (OSStatus \(status))")
            return
        }

        let timer = DispatchSource.makeTimerSource(queue: drainQueue)
        timer.schedule(deadline: .now() + .milliseconds(32), repeating: .milliseconds(32))
        timer.setEventHandler { [weak self] in
            self?.drainAndResample()
        }
        timer.resume()
        drainTimer = timer
        isRunning = true
    }

    func stop() {
        guard isRunning else { return }
        drainTimer?.cancel()
        drainTimer = nil
        cleanup()
        isRunning = false
    }

    private func cleanup() {
        if let procID = ioProcID, aggregateDeviceID != AudioObjectID(kAudioObjectUnknown) {
            AudioDeviceStop(aggregateDeviceID, procID)
            AudioDeviceDestroyIOProcID(aggregateDeviceID, procID)
            ioProcID = nil
        }
        if aggregateDeviceID != AudioObjectID(kAudioObjectUnknown) {
            AudioHardwareDestroyAggregateDevice(aggregateDeviceID)
            aggregateDeviceID = AudioObjectID(kAudioObjectUnknown)
        }
        if tapID != AudioObjectID(kAudioObjectUnknown) {
            AudioHardwareDestroyProcessTap(tapID)
            tapID = AudioObjectID(kAudioObjectUnknown)
        }
    }

    /// Runs on Core Audio's real-time thread: zero locks, zero heap allocations.
    private func handleRealTimeInput(_ inputListPtr: UnsafePointer<AudioBufferList>) {
        let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inputListPtr))
        if abl.isEmpty { return }

        if abl.count >= 2 {
            // Non-interleaved stereo/multi-channel: average all channels per frame
            guard let ptr0 = abl[0].mData else { return }
            let frames = Int(abl[0].mDataByteSize) / MemoryLayout<Float>.size
            let chCount = abl.count
            let invCh = 1.0 / Float(chCount)
            let p0 = ptr0.assumingMemoryBound(to: Float.self)
            let p1 = abl[1].mData?.assumingMemoryBound(to: Float.self)
            for i in 0..<frames {
                var sum = p0[i]
                if let p1 = p1 {
                    sum += p1[i]
                }
                if chCount > 2 {
                    for c in 2..<chCount {
                        if let pc = abl[c].mData?.assumingMemoryBound(to: Float.self) {
                            sum += pc[i]
                        }
                    }
                }
                ringBuffer.pushMono(sum * invCh)
            }
        } else {
            // Interleaved single buffer
            let buf = abl[0]
            guard let raw = buf.mData else { return }
            let totalFloats = Int(buf.mDataByteSize) / MemoryLayout<Float>.size
            let ch = max(1, Int(buf.mNumberChannels))
            let frames = totalFloats / ch
            let ptr = raw.assumingMemoryBound(to: Float.self)
            if ch == 1 {
                for i in 0..<frames {
                    ringBuffer.pushMono(ptr[i])
                }
            } else {
                let invCh = 1.0 / Float(ch)
                for f in 0..<frames {
                    var sum: Float = 0
                    let base = f * ch
                    for c in 0..<ch {
                        sum += ptr[base + c]
                    }
                    ringBuffer.pushMono(sum * invCh)
                }
            }
        }
    }

    private func drainAndResample() {
        let count = ringBuffer.pop(into: &scratchRead, maxCount: 8192)
        if count <= 0 { return }

        // Track completely-zero stream (typical sign of ungranted macOS audio recording permission)
        var peak: Float = 0
        vDSP_maxmgv(scratchRead, 1, &peak, vDSP_Length(count))
        if peak < 1e-7 {
            zeroSecondsAccum += Double(count) / sourceSampleRate
            if !warnedSilence && zeroSecondsAccum >= 8.0 {
                warnedSilence = true
                onSilencePermissionHint?()
            }
        } else {
            zeroSecondsAccum = 0.0
            warnedSilence = false
        }

        let targetRate = 16_000.0
        if abs(sourceSampleRate - targetRate) < 1.0 {
            let chunk = Array(scratchRead[0..<count])
            onPCM16k?(chunk)
            return
        }

        // Append into carry buffer and resample smoothly to 16 kHz
        resampleCarry.append(contentsOf: scratchRead[0..<count])
        let step = sourceSampleRate / targetRate
        var out: [Float] = []
        out.reserveCapacity(Int(Double(resampleCarry.count) / step) + 2)

        while resamplePhase + 1.0 < Double(resampleCarry.count) {
            let idx = Int(resamplePhase)
            let frac = Float(resamplePhase - Double(idx))
            let s0 = resampleCarry[idx]
            let s1 = resampleCarry[idx + 1]
            out.append(s0 + (s1 - s0) * frac)
            resamplePhase += step
        }

        let consumed = Int(resamplePhase)
        if consumed > 0 {
            if consumed >= resampleCarry.count {
                resampleCarry.removeAll(keepingCapacity: true)
            } else {
                resampleCarry.removeFirst(consumed)
            }
            resamplePhase -= Double(consumed)
        }

        if !out.isEmpty {
            onPCM16k?(out)
        }
    }
}
