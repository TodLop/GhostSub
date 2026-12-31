import AppKit

@MainActor
final class AppController: NSObject, NSApplicationDelegate, NSWindowDelegate, NSPopoverDelegate {
    private static let supportedTargetLanguages: [(code: String, title: String)] = [
        ("ko", "한국어 (KO)"),
        ("en", "영어 (EN)"),
        ("ja", "일본어 (JA)"),
        ("zh", "중국어 (ZH)"),
        ("es", "스페인어 (ES)"),
        ("fr", "프랑스어 (FR)"),
        ("de", "독일어 (DE)"),
    ]

    private let defaults = UserDefaults.standard
    private let opacitySteps: [CGFloat] = [0.72, 0.50, 0.88, 0.0]
    private let maxHistoryEntries = 100

    private var statusItem: NSStatusItem!
    private var panel: SubtitlePanel!
    private var unlockPill: UnlockPillPanel!
    private var overlayView: SubtitleOverlayView!
    private var settingsPopover: NSPopover!
    private var settingsVC: SettingsPopoverViewController!

    private let audioTap = AudioTapCapture()
    private let worker = WorkerBridge()

    // Persisted preferences
    private var language: String = "ja"
    private var targetLanguage: String = "ko"
    private var sttModel: String = "cohere-nano"
    private var translateModel: String = "translategemma-4b"
    private var performanceProfile: String = "standard"
    private var segmentationMode: String = "sentence"
    private var autoPresetEnabled: Bool = true
    private var translateEnabled: Bool = true
    private var translateInstalled: Bool = false
    private var installedSttModels: Set<String> = []
    private var installedTranslateModels: Set<String> = []
    private var displayMode: SubtitleDisplayMode = .dual
    private var fontSize: CGFloat = 24
    private var opacityIndex: Int = 0
    private var isPaused: Bool = false
    private var isClickThroughLocked: Bool = false

    // Rolling multi-turn subtitle history (oldest -> newest)
    private var entries: [SubtitleEntry] = []

    // One subtitle held on screen. A copy, so it stays after the line leaves the history. Memory only, like the history
    private var pinned: SubtitleEntry?
    private var pinnedGrowth: CGFloat = 0

    // Menu items needing dynamic updates
    private var lockMenuItem: NSMenuItem!
    private var pauseMenuItem: NSMenuItem!
    private var pinMenuItem: NSMenuItem!
    private var hardwareInfoMenuItem: NSMenuItem!
    private var preset16GBMenuItem: NSMenuItem!
    private var preset32GBMenuItem: NSMenuItem!
    private var translateMenuItem: NSMenuItem!
    private var translateGemmaMenuItem: NSMenuItem!
    private var translateHyMtMenuItem: NSMenuItem!
    private var translateQwen3MenuItem: NSMenuItem!
    private var nano8bitModelMenuItem: NSMenuItem!
    private var nanoModelMenuItem: NSMenuItem!
    private var fullModelMenuItem: NSMenuItem!
    private var standardProfileMenuItem: NSMenuItem!
    private var ecoProfileMenuItem: NSMenuItem!
    private var sentenceModeMenuItem: NSMenuItem!
    private var fastModeMenuItem: NSMenuItem!
    private var targetLangMenuItems: [String: NSMenuItem] = [:]

    func applicationDidFinishLaunching(_ notification: Notification) {
        loadPreferences()
        setupPanel()
        setupStatusBarMenu()
        wireCallbacks()
        startServices()
    }

    func applicationWillTerminate(_ notification: Notification) {
        savePanelFrame()
        audioTap.stop()
        worker.stop()
    }

    private var systemRamGB: Double {
        Double(ProcessInfo.processInfo.physicalMemory) / Double(1024 * 1024 * 1024)
    }

    private var isLowMemoryMac: Bool {
        systemRamGB <= 18.0
    }

    private func loadPreferences() {
        if defaults.object(forKey: "autoPresetEnabled") != nil {
            autoPresetEnabled = defaults.bool(forKey: "autoPresetEnabled")
        } else {
            autoPresetEnabled = true
        }

        let defaultStt = isLowMemoryMac ? "cohere-nano-8bit" : "cohere-nano"
        let defaultTranslate = isLowMemoryMac ? "hy-mt-1.8b" : "translategemma-4b"
        let defaultProfile = isLowMemoryMac ? "eco" : "standard"

        language = defaults.string(forKey: "language") ?? "ja"
        targetLanguage = defaults.string(forKey: "targetLanguage") ?? "ko"
        if autoPresetEnabled && isLowMemoryMac {
            sttModel = "cohere-nano-8bit"
            translateModel = "hy-mt-1.8b"
            performanceProfile = "eco"
        } else {
            sttModel = defaults.string(forKey: "sttModel") ?? defaultStt
            translateModel = defaults.string(forKey: "translateModel") ?? defaultTranslate
            let savedProfile = defaults.string(forKey: "performanceProfile") ?? defaultProfile
            performanceProfile = (savedProfile == "eco") ? "eco" : "standard"
        }
        let savedSeg = defaults.string(forKey: "segmentationMode") ?? "sentence"
        segmentationMode = (savedSeg == "fast") ? "fast" : "sentence"
        if defaults.object(forKey: "translateEnabled") != nil {
            translateEnabled = defaults.bool(forKey: "translateEnabled")
        }
        if let rawMode = defaults.string(forKey: "displayMode"),
           let mode = SubtitleDisplayMode(rawValue: rawMode) {
            displayMode = mode
        }
        let savedFont = defaults.double(forKey: "fontSize")
        if savedFont >= 14 { fontSize = CGFloat(savedFont) }
        opacityIndex = defaults.integer(forKey: "opacityIndex") % opacitySteps.count
    }

    private func savePanelFrame() {
        var frame = panel.frame
        frame.size.height -= pinnedGrowth  // The held line is gone after a restart
        defaults.set(NSStringFromRect(frame), forKey: "panelFrame")
    }

    private func defaultBottomCenterFrame() -> NSRect {
        let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let width: CGFloat = min(900, max(580, screen.width * 0.64))
        let height: CGFloat = 210
        let x = screen.midX - width / 2
        let y = screen.minY + 42
        return NSRect(x: x, y: y, width: width, height: height)
    }

    private func setupPanel() {
        let initialFrame: NSRect
        if let saved = defaults.string(forKey: "panelFrame") {
            let parsed = NSRectFromString(saved)
            initialFrame = (parsed.width >= 300 && parsed.height >= 72) ? parsed : defaultBottomCenterFrame()
        } else {
            initialFrame = defaultBottomCenterFrame()
        }

        panel = SubtitlePanel(
            contentRect: initialFrame,
            styleMask: [.borderless, .resizable, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isFloatingPanel = true
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.isMovableByWindowBackground = true
        panel.minSize = NSSize(width: 340, height: 78)
        panel.maxSize = NSSize(width: 1920, height: 820)
        panel.delegate = self

        overlayView = SubtitleOverlayView(frame: NSRect(origin: .zero, size: initialFrame.size))
        overlayView.autoresizingMask = [.width, .height]
        overlayView.applyFontSize(fontSize)
        overlayView.applyBackgroundAlpha(opacitySteps[opacityIndex])
        overlayView.setLanguageSelection(language)
        overlayView.setTargetLanguageSelection(targetLanguage)
        overlayView.setDisplayMode(displayMode)
        overlayView.setTranslateState(enabled: translateEnabled, installed: translateInstalled)

        panel.contentView = overlayView
        panel.orderFrontRegardless()

        unlockPill = UnlockPillPanel()
        unlockPill.onUnlock = { [weak self] in
            self?.setClickThroughLocked(false)
        }

        settingsVC = SettingsPopoverViewController()
        settingsPopover = NSPopover()
        settingsPopover.contentViewController = settingsVC
        settingsPopover.behavior = .transient
        settingsPopover.animates = true
        settingsPopover.appearance = NSAppearance(named: .darkAqua)
        settingsPopover.delegate = self
    }

    func popoverDidClose(_ notification: Notification) {
        overlayView.setSettingsPopoverOpen(false)
    }

    func windowDidMove(_ notification: Notification) {
        savePanelFrame()
        if isClickThroughLocked { unlockPill.positionAtTopRight(of: panel.frame) }
    }

    func windowDidResize(_ notification: Notification) {
        savePanelFrame()
        if isClickThroughLocked { unlockPill.positionAtTopRight(of: panel.frame) }
    }

    private func setupStatusBarMenu() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let button = statusItem.button {
            if let img = NSImage(systemSymbolName: "captions.bubble.fill", accessibilityDescription: "GhostSub") {
                img.isTemplate = true
                button.image = img
            } else {
                button.title = "CC"
            }
            button.toolTip = "GhostSub 실시간 자막"
        }

        let menu = NSMenu()

        let toggleShow = NSMenuItem(title: "자막 바 보이기 / 숨기기", action: #selector(menuToggleVisibility), keyEquivalent: "h")
        toggleShow.target = self
        menu.addItem(toggleShow)

        pauseMenuItem = NSMenuItem(title: "캡처 일시정지", action: #selector(menuTogglePause), keyEquivalent: "p")
        pauseMenuItem.target = self
        menu.addItem(pauseMenuItem)

        lockMenuItem = NSMenuItem(title: "클릭 통과 잠금 (유튜브 버튼 클릭)", action: #selector(menuToggleLock), keyEquivalent: "l")
        lockMenuItem.target = self
        menu.addItem(lockMenuItem)

        pinMenuItem = NSMenuItem(title: "지금 자막 붙잡아두기", action: #selector(menuTogglePin), keyEquivalent: "b")
        pinMenuItem.target = self
        menu.addItem(pinMenuItem)

        let clearHistory = NSMenuItem(title: "자막 기록 비우기", action: #selector(menuClearHistory), keyEquivalent: "k")
        clearHistory.target = self
        menu.addItem(clearHistory)

        menu.addItem(.separator())

        let ramRounded = Int(systemRamGB.rounded())
        let recLabel = isLowMemoryMac ? "16GB 초경량 권장" : "표준 권장"
        hardwareInfoMenuItem = NSMenuItem(title: "시스템 메모리: \(ramRounded) GB (\(recLabel))", action: nil, keyEquivalent: "")
        hardwareInfoMenuItem.isEnabled = false
        menu.addItem(hardwareInfoMenuItem)

        preset16GBMenuItem = NSMenuItem(title: "프리셋: 16GB 초경량 (~1.8GB · 8-bit + HY-MT + 절전)", action: #selector(menuApply16GBPreset), keyEquivalent: "")
        preset16GBMenuItem.target = self
        menu.addItem(preset16GBMenuItem)

        preset32GBMenuItem = NSMenuItem(title: "프리셋: 32GB 고품질 (~3.6GB · BF16 + Gemma 4B + 표준)", action: #selector(menuApply32GBPreset), keyEquivalent: "")
        preset32GBMenuItem.target = self
        menu.addItem(preset32GBMenuItem)

        menu.addItem(.separator())

        translateMenuItem = NSMenuItem(title: "실시간 번역 활성화", action: #selector(menuToggleTranslate), keyEquivalent: "t")
        translateMenuItem.target = self
        menu.addItem(translateMenuItem)

        let targetLangParent = NSMenuItem(title: "출력 언어 (번역 결과)", action: nil, keyEquivalent: "")
        let targetLangSubmenu = NSMenu()
        targetLangMenuItems.removeAll()
        for entry in Self.supportedTargetLanguages {
            let item = NSMenuItem(title: entry.title, action: #selector(menuSelectTargetLanguage(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = entry.code
            targetLangSubmenu.addItem(item)
            targetLangMenuItems[entry.code] = item
        }
        targetLangParent.submenu = targetLangSubmenu
        menu.addItem(targetLangParent)

        translateGemmaMenuItem = NSMenuItem(title: "번역 모델: TranslateGemma 4B (고품질 · ~2.1GB)", action: #selector(menuSelectTranslateGemma), keyEquivalent: "")
        translateGemmaMenuItem.target = self
        menu.addItem(translateGemmaMenuItem)

        translateHyMtMenuItem = NSMenuItem(title: "번역 모델: HY-MT 1.8B (16GB 초경량 · ~1.0GB)", action: #selector(menuSelectTranslateHyMt), keyEquivalent: "")
        translateHyMtMenuItem.target = self
        menu.addItem(translateHyMtMenuItem)

        translateQwen3MenuItem = NSMenuItem(title: "번역 모델: Qwen3 1.7B (Apache-2.0 · ~1.0GB)", action: #selector(menuSelectTranslateQwen3), keyEquivalent: "")
        translateQwen3MenuItem.target = self
        menu.addItem(translateQwen3MenuItem)

        menu.addItem(.separator())

        nano8bitModelMenuItem = NSMenuItem(title: "STT: Cohere 2.0 Nano 8-bit (16GB 추천 · ~480MB)", action: #selector(menuSelectNano8bit), keyEquivalent: "")
        nano8bitModelMenuItem.target = self
        menu.addItem(nano8bitModelMenuItem)

        nanoModelMenuItem = NSMenuItem(title: "STT: Cohere 2.0 Nano BF16 (표준 · ~900MB)", action: #selector(menuSelectNano), keyEquivalent: "")
        nanoModelMenuItem.target = self
        menu.addItem(nanoModelMenuItem)

        fullModelMenuItem = NSMenuItem(title: "STT: Cohere 2.0 2B (고정밀 · ~4.0GB)", action: #selector(menuSelect2B), keyEquivalent: "")
        fullModelMenuItem.target = self
        menu.addItem(fullModelMenuItem)

        menu.addItem(.separator())

        standardProfileMenuItem = NSMenuItem(title: "성능 모드: 표준 (빠른 중간 자막)", action: #selector(menuSelectStandardProfile), keyEquivalent: "")
        standardProfileMenuItem.target = self
        menu.addItem(standardProfileMenuItem)

        ecoProfileMenuItem = NSMenuItem(title: "성능 모드: 절전 / 16GB (GPU·발열 절감)", action: #selector(menuSelectEcoProfile), keyEquivalent: "")
        ecoProfileMenuItem.target = self
        menu.addItem(ecoProfileMenuItem)

        menu.addItem(.separator())

        sentenceModeMenuItem = NSMenuItem(title: "문장 방식: 문장 완성 우선 (추천)", action: #selector(menuSelectSentenceMode), keyEquivalent: "")
        sentenceModeMenuItem.target = self
        menu.addItem(sentenceModeMenuItem)

        fastModeMenuItem = NSMenuItem(title: "문장 방식: 빠른 반응 (짧은 호흡)", action: #selector(menuSelectFastMode), keyEquivalent: "")
        fastModeMenuItem.target = self
        menu.addItem(fastModeMenuItem)

        menu.addItem(.separator())

        let resetPos = NSMenuItem(title: "위치/크기 하단 중앙 초기화", action: #selector(menuResetFrame), keyEquivalent: "r")
        resetPos.target = self
        menu.addItem(resetPos)

        let openModels = NSMenuItem(title: "~/Models 폴더 열기", action: #selector(menuOpenModels), keyEquivalent: "")
        openModels.target = self
        menu.addItem(openModels)

        menu.addItem(.separator())

        let quitItem = NSMenuItem(title: "GhostSub 종료", action: #selector(menuQuit), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu
        refreshMenuStates()
    }

    private func modelTitle(_ base: String, key: String, installed: Set<String>) -> String {
        if installed.isEmpty || installed.contains(key) {
            return base
        }
        return "\(base) [미설치]"
    }

    private func refreshMenuStates() {
        lockMenuItem.state = isClickThroughLocked ? .on : .off
        lockMenuItem.title = isClickThroughLocked ? "클릭 통과 잠금 해제" : "클릭 통과 잠금 (유튜브 버튼 클릭)"
        pauseMenuItem.title = isPaused ? "캡처 재개" : "캡처 일시정지"
        translateMenuItem.state = (translateEnabled && translateInstalled) ? .on : .off
        translateGemmaMenuItem.state = (translateModel == "translategemma-4b") ? .on : .off
        translateHyMtMenuItem.state = (translateModel == "hy-mt-1.8b") ? .on : .off
        translateQwen3MenuItem.state = (translateModel == "qwen3-1.7b") ? .on : .off
        translateGemmaMenuItem.title = modelTitle("번역 모델: TranslateGemma 4B (고품질 · ~2.1GB)", key: "translategemma-4b", installed: installedTranslateModels)
        translateHyMtMenuItem.title = modelTitle("번역 모델: HY-MT 1.8B (16GB 초경량 · ~1.0GB)", key: "hy-mt-1.8b", installed: installedTranslateModels)
        translateQwen3MenuItem.title = modelTitle("번역 모델: Qwen3 1.7B (Apache-2.0 · ~1.0GB)", key: "qwen3-1.7b", installed: installedTranslateModels)

        nano8bitModelMenuItem.state = (sttModel == "cohere-nano-8bit") ? .on : .off
        nanoModelMenuItem.state = (sttModel == "cohere-nano") ? .on : .off
        fullModelMenuItem.state = (sttModel == "cohere-2b") ? .on : .off
        nano8bitModelMenuItem.title = modelTitle("STT: Cohere 2.0 Nano 8-bit (16GB 추천 · ~480MB)", key: "cohere-nano-8bit", installed: installedSttModels)
        nanoModelMenuItem.title = modelTitle("STT: Cohere 2.0 Nano BF16 (표준 · ~900MB)", key: "cohere-nano", installed: installedSttModels)
        fullModelMenuItem.title = modelTitle("STT: Cohere 2.0 2B (고정밀 · ~4.0GB)", key: "cohere-2b", installed: installedSttModels)

        standardProfileMenuItem.state = (performanceProfile == "standard") ? .on : .off
        ecoProfileMenuItem.state = (performanceProfile == "eco") ? .on : .off
        sentenceModeMenuItem.state = (segmentationMode == "sentence") ? .on : .off
        fastModeMenuItem.state = (segmentationMode == "fast") ? .on : .off

        for (code, item) in targetLangMenuItems {
            item.state = (code == targetLanguage) ? .on : .off
        }

        let is16GBPreset = (sttModel == "cohere-nano-8bit" && translateModel == "hy-mt-1.8b" && performanceProfile == "eco")
        let is32GBPreset = (sttModel == "cohere-nano" && translateModel == "translategemma-4b" && performanceProfile == "standard")
        preset16GBMenuItem.state = is16GBPreset ? .on : .off
        preset32GBMenuItem.state = is32GBPreset ? .on : .off

        syncSettingsPopover()
    }

    private func makeSettingsSnapshot() -> SettingsSnapshot {
        SettingsSnapshot(
            systemRamGB: Int(systemRamGB.rounded()),
            isLowMemoryMac: isLowMemoryMac,
            autoPresetEnabled: autoPresetEnabled,
            sourceLanguage: language,
            targetLanguage: targetLanguage,
            sttModel: sttModel,
            translateModel: translateModel,
            installedSttModels: installedSttModels,
            installedTranslateModels: installedTranslateModels,
            performanceProfile: performanceProfile,
            segmentationMode: segmentationMode,
            fontSize: fontSize,
            translateEnabled: translateEnabled
        )
    }

    private func syncSettingsPopover() {
        settingsVC?.apply(makeSettingsSnapshot())
    }

    private func toggleSettingsPopover(relativeTo anchor: NSView) {
        if settingsPopover.isShown {
            settingsPopover.performClose(nil)
            overlayView.setSettingsPopoverOpen(false)
        } else {
            syncSettingsPopover()
            overlayView.setSettingsPopoverOpen(true)
            settingsPopover.show(relativeTo: anchor.bounds, of: anchor, preferredEdge: .maxY)
        }
    }

    private func wireCallbacks() {
        overlayView.onTogglePause = { [weak self] in self?.togglePause() }
        overlayView.onSelectLanguage = { [weak self] lang in self?.setLanguage(lang) }
        overlayView.onSelectTargetLanguage = { [weak self] lang in self?.setTargetLanguage(lang) }
        overlayView.onToggleTranslate = { [weak self] in self?.toggleTranslate() }
        overlayView.onCycleMode = { [weak self] in self?.cycleDisplayMode() }
        overlayView.onToggleSettings = { [weak self] anchor in self?.toggleSettingsPopover(relativeTo: anchor) }
        overlayView.onLockClickThrough = { [weak self] in
            guard let self else { return }
            self.setClickThroughLocked(!self.isClickThroughLocked)
        }
        overlayView.onPickLine = { [weak self] id in
            guard let self else { return }
            // Pressing the held line again lets it go
            self.pin(self.pinned?.id == id ? nil : self.entries.last { $0.id == id })
        }
        overlayView.onReleaseLine = { [weak self] in self?.pin(nil) }
        overlayView.onPinnedResize = { [weak self] delta in self?.growPanel(by: delta) }
        overlayView.onQuit = { NSApplication.shared.terminate(nil) }

        settingsVC.onToggleAutoPreset = { [weak self] enabled in self?.setAutoPresetEnabled(enabled) }
        settingsVC.onApplyPreset = { [weak self] preset in
            if preset == "16gb" {
                self?.menuApply16GBPreset()
            } else {
                self?.menuApply32GBPreset()
            }
        }
        settingsVC.onSelectSourceLanguage = { [weak self] lang in self?.setLanguage(lang) }
        settingsVC.onSelectTargetLanguage = { [weak self] lang in self?.setTargetLanguage(lang) }
        settingsVC.onSelectSttModel = { [weak self] model in self?.selectSttModel(model) }
        settingsVC.onSelectTranslateModel = { [weak self] model in self?.selectTranslateModel(model) }
        settingsVC.onSelectSegmentationMode = { [weak self] mode in self?.setSegmentationMode(mode) }
        settingsVC.onSelectPerformanceProfile = { [weak self] prof in self?.setPerformanceProfile(prof) }
        settingsVC.onAdjustFont = { [weak self] delta in self?.adjustFont(delta) }
        settingsVC.onCycleOpacity = { [weak self] in self?.cycleOpacity() }
        settingsVC.onClearHistory = { [weak self] in self?.menuClearHistory() }
        settingsVC.onOpenModels = { [weak self] in self?.menuOpenModels() }

        audioTap.onPCM16k = { [weak self] samples in
            self?.worker.sendPCM(samples)
        }
        audioTap.onError = { [weak self] msg in
            Task { @MainActor in
                self?.showStatusBanner(msg, secondary: "시스템 설정 > 개인정보 보호 및 보안 > 화면 및 시스템 오디오 녹음 확인")
            }
        }
        audioTap.onSilencePermissionHint = { [weak self] in
            Task { @MainActor in
                guard let self, self.entries.isEmpty else { return }
                self.showStatusBanner(
                    "오디오 대기 중 (소리가 나는데 자막이 안 뜨면 권한 확인)",
                    secondary: "시스템 설정 > 개인정보 보호 및 보안 > 화면 및 시스템 오디오 녹음에서 GhostSub 허용"
                )
            }
        }

        worker.onEvent = { [weak self] event in
            self?.handleWorkerEvent(event)
        }
        worker.onTerminated = { [weak self] code in
            self?.showStatusBanner("MLX 워커 종료됨 (code \(code))", secondary: "앱을 재시작해 주세요")
        }
    }

    private func startServices() {
        worker.start(
            language: language,
            targetLanguage: targetLanguage,
            sttModel: sttModel,
            translateModel: translateModel,
            translateEnabled: translateEnabled,
            profile: performanceProfile,
            segmentationMode: segmentationMode
        )
        audioTap.start()
    }

    private func handleWorkerEvent(_ event: WorkerEvent) {
        switch event.type {
        case "ready":
            if let inst = event.translateInstalled { translateInstalled = inst }
            if let en = event.translateEnabled { translateEnabled = en }
            if let stt = event.sttModel { sttModel = stt }
            if let tr = event.translateModel { translateModel = tr }
            if let list = event.installedSttModels { installedSttModels = Set(list) }
            if let list = event.installedTranslateModels { installedTranslateModels = Set(list) }
            if let prof = event.profile { performanceProfile = prof }
            if let seg = event.segmentationMode { segmentationMode = seg }
            if let tgt = event.targetLanguage { targetLanguage = tgt }
            overlayView.setTranslateState(enabled: translateEnabled, installed: translateInstalled)
            overlayView.setLanguageSelection(language)
            overlayView.setTargetLanguageSelection(targetLanguage)
            refreshMenuStates()
            if entries.isEmpty {
                let trNote = translateInstalled
                    ? (translateEnabled ? "번역 ON (\(translateModel) → \(targetLanguage.uppercased()))" : "번역 OFF")
                    : "원문 모드 (번역 모델 미설치)"
                showStatusBanner("실시간 자막 준비 완료 (\(sttModel))", secondary: "\(trNote) · 상단 ⚙에서 언어·모델·프리셋 변경")
            }

        case "state":
            if let inst = event.translateInstalled { translateInstalled = inst }
            if let en = event.translateEnabled { translateEnabled = en }
            if let stt = event.sttModel { sttModel = stt }
            if let tr = event.translateModel { translateModel = tr }
            if let list = event.installedSttModels { installedSttModels = Set(list) }
            if let list = event.installedTranslateModels { installedTranslateModels = Set(list) }
            if let lang = event.language { language = lang }
            if let tgt = event.targetLanguage { targetLanguage = tgt }
            if let prof = event.profile { performanceProfile = prof }
            if let seg = event.segmentationMode { segmentationMode = seg }
            overlayView.setTranslateState(enabled: translateEnabled, installed: translateInstalled)
            overlayView.setLanguageSelection(language)
            overlayView.setTargetLanguageSelection(targetLanguage)
            refreshMenuStates()

        case "activity":
            overlayView.setSpeaking(event.speaking)

        case "subtitle":
            if let idx = entries.lastIndex(where: { $0.id == event.utteranceId }) {
                entries[idx].original = event.text
                entries[idx].isPartial = !event.isFinal
                refreshPinned(from: entries[idx])
            } else {
                entries.append(
                    SubtitleEntry(
                        id: event.utteranceId,
                        original: event.text,
                        translation: "",
                        isPartial: !event.isFinal
                    )
                )
                if entries.count > maxHistoryEntries {
                    entries.removeFirst(entries.count - maxHistoryEntries)
                }
            }
            renderCurrentSubtitles()

        case "translation":
            // Attach late-arriving translations safely to their exact utterance in history
            if let idx = entries.lastIndex(where: { $0.id == event.utteranceId }) {
                entries[idx].translation = event.translation
                if event.isFinal {
                    entries[idx].isPartial = false
                }
                refreshPinned(from: entries[idx])
                renderCurrentSubtitles()
            }

        case "status":
            if event.level == "error" || entries.isEmpty {
                showStatusBanner(event.message, secondary: "")
            }

        default:
            break
        }
    }

    private func showStatusBanner(_ primary: String, secondary: String) {
        overlayView.updateBanner(primary: primary, secondary: secondary)
    }

    private func renderCurrentSubtitles() {
        guard !entries.isEmpty else { return }
        let useTranslation = translateEnabled && translateInstalled

        let rows: [RenderedRow] = entries.map { entry in
            let hasTr = useTranslation && !entry.translation.isEmpty
            switch displayMode {
            case .dual:
                if hasTr {
                    return RenderedRow(id: entry.id, primary: entry.translation, secondary: entry.original, isPartial: entry.isPartial)
                } else {
                    return RenderedRow(id: entry.id, primary: entry.original, secondary: "", isPartial: entry.isPartial)
                }
            case .translationOnly:
                let text = hasTr ? entry.translation : entry.original
                return RenderedRow(id: entry.id, primary: text, secondary: "", isPartial: entry.isPartial)
            case .originalOnly:
                return RenderedRow(id: entry.id, primary: entry.original, secondary: "", isPartial: entry.isPartial)
            }
        }
        overlayView.updateRows(rows)
    }

    // MARK: - Held line

    private func pin(_ entry: SubtitleEntry?) {
        pinned = entry
        overlayView.setPinned(entry)
        pinMenuItem.title = entry == nil ? "지금 자막 붙잡아두기" : "붙잡은 자막 놓기"
    }

    /// A line held while it is still being spoken or translated keeps filling in.
    private func refreshPinned(from entry: SubtitleEntry) {
        guard pinned?.id == entry.id else { return }
        pinned = entry
        overlayView.setPinned(entry)
    }

    /// Grows the panel upward so the live rows stay where they were, and gives back only what it took.
    private func growPanel(by delta: CGFloat) {
        var frame = panel.frame
        let change = delta > 0 ? min(delta, max(0, panel.maxSize.height - frame.height)) : -min(-delta, pinnedGrowth)
        pinnedGrowth += change
        frame.size.height += change
        if change > 0, let top = panel.screen?.visibleFrame.maxY, frame.maxY > top {
            frame.origin.y -= frame.maxY - top
        }
        panel.setFrame(frame, display: true)
    }

    // MARK: - Actions

    private func togglePause() {
        isPaused.toggle()
        overlayView.setPaused(isPaused)
        worker.sendControl(["cmd": "pause", "paused": isPaused])
        refreshMenuStates()
    }

    private func setLanguage(_ lang: String) {
        language = lang
        defaults.set(lang, forKey: "language")
        overlayView.setLanguageSelection(lang)
        worker.sendControl(["cmd": "set_language", "language": lang])
        refreshMenuStates()
    }

    private func setTargetLanguage(_ lang: String) {
        targetLanguage = lang
        defaults.set(lang, forKey: "targetLanguage")
        overlayView.setTargetLanguageSelection(lang)
        worker.sendControl(["cmd": "set_target_language", "target_language": lang])
        refreshMenuStates()
    }

    private func setAutoPresetEnabled(_ enabled: Bool) {
        autoPresetEnabled = enabled
        defaults.set(enabled, forKey: "autoPresetEnabled")
        if enabled && isLowMemoryMac {
            applyPreset(stt: "cohere-nano-8bit", translate: "hy-mt-1.8b", profile: "eco")
        } else {
            refreshMenuStates()
        }
    }

    private func setSegmentationMode(_ mode: String) {
        segmentationMode = (mode == "fast") ? "fast" : "sentence"
        defaults.set(segmentationMode, forKey: "segmentationMode")
        worker.sendControl(["cmd": "set_segmentation_mode", "mode": segmentationMode])
        refreshMenuStates()
    }

    private func toggleTranslate() {
        let next = !translateEnabled
        translateEnabled = next
        defaults.set(next, forKey: "translateEnabled")
        worker.sendControl(["cmd": "set_translate", "enabled": next])
        overlayView.setTranslateState(enabled: translateEnabled, installed: translateInstalled)
        refreshMenuStates()
        renderCurrentSubtitles()
    }

    private func cycleDisplayMode() {
        displayMode = displayMode.next()
        defaults.set(displayMode.rawValue, forKey: "displayMode")
        overlayView.setDisplayMode(displayMode)
        renderCurrentSubtitles()
    }

    private func adjustFont(_ delta: CGFloat) {
        fontSize = max(14, min(52, fontSize + delta))
        defaults.set(Double(fontSize), forKey: "fontSize")
        overlayView.applyFontSize(fontSize)
        syncSettingsPopover()
    }

    private func cycleOpacity() {
        opacityIndex = (opacityIndex + 1) % opacitySteps.count
        defaults.set(opacityIndex, forKey: "opacityIndex")
        overlayView.applyBackgroundAlpha(opacitySteps[opacityIndex])
    }

    private func setClickThroughLocked(_ locked: Bool) {
        isClickThroughLocked = locked
        if locked && settingsPopover.isShown {
            settingsPopover.performClose(nil)
            overlayView.setSettingsPopoverOpen(false)
        }
        panel.ignoresMouseEvents = locked
        overlayView.setLocked(locked)

        if locked {
            unlockPill.positionAtTopRight(of: panel.frame)
            if unlockPill.parent !== panel {
                panel.addChildWindow(unlockPill, ordered: .above)
            }
            unlockPill.orderFrontRegardless()
        } else {
            if unlockPill.parent === panel {
                panel.removeChildWindow(unlockPill)
            }
            unlockPill.orderOut(nil)
        }
        refreshMenuStates()
    }

    // MARK: - Menu Selectors

    @objc private func menuToggleVisibility() {
        if panel.isVisible {
            if settingsPopover.isShown {
                settingsPopover.performClose(nil)
                overlayView.setSettingsPopoverOpen(false)
            }
            panel.orderOut(nil)
            unlockPill.orderOut(nil)
        } else {
            panel.orderFrontRegardless()
            if isClickThroughLocked {
                unlockPill.positionAtTopRight(of: panel.frame)
                unlockPill.orderFrontRegardless()
            }
        }
    }

    @objc private func menuTogglePause() { togglePause() }
    @objc private func menuTogglePin() { pin(pinned == nil ? entries.last : nil) }
    @objc private func menuToggleLock() { setClickThroughLocked(!isClickThroughLocked) }
    @objc private func menuToggleTranslate() { toggleTranslate() }

    @objc private func menuClearHistory() {
        entries.removeAll()
        pin(nil)
        worker.sendControl(["cmd": "clear"])
        showStatusBanner("자막 기록을 비웠습니다", secondary: "새 발화가 감지되면 표시됩니다")
    }

    @objc private func menuApply16GBPreset() {
        applyPreset(stt: "cohere-nano-8bit", translate: "hy-mt-1.8b", profile: "eco")
    }

    @objc private func menuApply32GBPreset() {
        if isLowMemoryMac && autoPresetEnabled {
            autoPresetEnabled = false
            defaults.set(false, forKey: "autoPresetEnabled")
        }
        applyPreset(stt: "cohere-nano", translate: "translategemma-4b", profile: "standard")
    }

    @objc private func menuSelectTargetLanguage(_ sender: NSMenuItem) {
        if let code = sender.representedObject as? String {
            setTargetLanguage(code)
        }
    }

    @objc private func menuSelectSentenceMode() { setSegmentationMode("sentence") }
    @objc private func menuSelectFastMode() { setSegmentationMode("fast") }

    private func applyPreset(stt: String, translate: String, profile: String) {
        setPerformanceProfile(profile)
        selectSttModel(stt)
        selectTranslateModel(translate)
    }

    @objc private func menuSelectTranslateGemma() { selectTranslateModel("translategemma-4b") }
    @objc private func menuSelectTranslateHyMt() { selectTranslateModel("hy-mt-1.8b") }
    @objc private func menuSelectTranslateQwen3() { selectTranslateModel("qwen3-1.7b") }

    private func selectTranslateModel(_ model: String) {
        if installedTranslateModels.isEmpty || installedTranslateModels.contains(model) {
            translateModel = model
            defaults.set(model, forKey: "translateModel")
        }
        worker.sendControl(["cmd": "set_translate_model", "model": model])
        refreshMenuStates()
    }

    @objc private func menuSelectNano8bit() { selectSttModel("cohere-nano-8bit") }
    @objc private func menuSelectNano() { selectSttModel("cohere-nano") }
    @objc private func menuSelect2B() { selectSttModel("cohere-2b") }

    private func selectSttModel(_ model: String) {
        if installedSttModels.isEmpty || installedSttModels.contains(model) {
            sttModel = model
            defaults.set(model, forKey: "sttModel")
        }
        worker.sendControl(["cmd": "set_stt_model", "model": model])
        refreshMenuStates()
    }

    @objc private func menuSelectStandardProfile() {
        setPerformanceProfile("standard")
    }

    @objc private func menuSelectEcoProfile() {
        setPerformanceProfile("eco")
    }

    private func setPerformanceProfile(_ profile: String) {
        performanceProfile = (profile == "eco") ? "eco" : "standard"
        defaults.set(performanceProfile, forKey: "performanceProfile")
        worker.sendControl(["cmd": "set_profile", "profile": performanceProfile])
        refreshMenuStates()
    }

    @objc private func menuResetFrame() {
        panel.setFrame(defaultBottomCenterFrame(), display: true, animate: true)
        savePanelFrame()
    }

    @objc private func menuOpenModels() {
        let modelsURL = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Models")
        NSWorkspace.shared.open(modelsURL)
    }

    @objc private func menuQuit() {
        NSApplication.shared.terminate(nil)
    }
}
