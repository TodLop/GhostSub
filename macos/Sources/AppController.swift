import AppKit

@MainActor
final class AppController: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private let defaults = UserDefaults.standard
    private let opacitySteps: [CGFloat] = [0.72, 0.50, 0.88, 0.0]
    private let maxHistoryEntries = 100

    private var statusItem: NSStatusItem!
    private var panel: SubtitlePanel!
    private var unlockPill: UnlockPillPanel!
    private var overlayView: SubtitleOverlayView!

    private let audioTap = AudioTapCapture()
    private let worker = WorkerBridge()

    // Persisted preferences
    private var language: String = "ja"
    private var targetLanguage: String = "ko"
    private var sttModel: String = "cohere-nano"
    private var translateEnabled: Bool = true
    private var translateInstalled: Bool = false
    private var displayMode: SubtitleDisplayMode = .dual
    private var fontSize: CGFloat = 24
    private var opacityIndex: Int = 0
    private var isPaused: Bool = false
    private var isClickThroughLocked: Bool = false

    // Rolling multi-turn subtitle history (oldest -> newest)
    private var entries: [SubtitleEntry] = []

    // Menu items needing dynamic updates
    private var lockMenuItem: NSMenuItem!
    private var pauseMenuItem: NSMenuItem!
    private var translateMenuItem: NSMenuItem!
    private var nanoModelMenuItem: NSMenuItem!
    private var fullModelMenuItem: NSMenuItem!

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

    private func loadPreferences() {
        language = defaults.string(forKey: "language") ?? "ja"
        targetLanguage = defaults.string(forKey: "targetLanguage") ?? "ko"
        sttModel = defaults.string(forKey: "sttModel") ?? "cohere-nano"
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
        defaults.set(NSStringFromRect(panel.frame), forKey: "panelFrame")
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
        overlayView.setDisplayMode(displayMode)
        overlayView.setTranslateState(enabled: translateEnabled, installed: translateInstalled)

        panel.contentView = overlayView
        panel.orderFrontRegardless()

        unlockPill = UnlockPillPanel()
        unlockPill.onUnlock = { [weak self] in
            self?.setClickThroughLocked(false)
        }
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

        let clearHistory = NSMenuItem(title: "자막 기록 비우기", action: #selector(menuClearHistory), keyEquivalent: "k")
        clearHistory.target = self
        menu.addItem(clearHistory)

        menu.addItem(.separator())

        translateMenuItem = NSMenuItem(title: "한국어 번역 (TranslateGemma 4B)", action: #selector(menuToggleTranslate), keyEquivalent: "t")
        translateMenuItem.target = self
        menu.addItem(translateMenuItem)

        nanoModelMenuItem = NSMenuItem(title: "STT: Cohere 2.0 Nano (초경량 · 추천)", action: #selector(menuSelectNano), keyEquivalent: "")
        nanoModelMenuItem.target = self
        menu.addItem(nanoModelMenuItem)

        fullModelMenuItem = NSMenuItem(title: "STT: Cohere 2.0 2B (고정밀)", action: #selector(menuSelect2B), keyEquivalent: "")
        fullModelMenuItem.target = self
        menu.addItem(fullModelMenuItem)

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

    private func refreshMenuStates() {
        lockMenuItem.state = isClickThroughLocked ? .on : .off
        lockMenuItem.title = isClickThroughLocked ? "클릭 통과 잠금 해제" : "클릭 통과 잠금 (유튜브 버튼 클릭)"
        pauseMenuItem.title = isPaused ? "캡처 재개" : "캡처 일시정지"
        translateMenuItem.state = (translateEnabled && translateInstalled) ? .on : .off
        nanoModelMenuItem.state = (sttModel == "cohere-nano") ? .on : .off
        fullModelMenuItem.state = (sttModel == "cohere-2b") ? .on : .off
    }

    private func wireCallbacks() {
        overlayView.onTogglePause = { [weak self] in self?.togglePause() }
        overlayView.onSelectLanguage = { [weak self] lang in self?.setLanguage(lang) }
        overlayView.onToggleTranslate = { [weak self] in self?.toggleTranslate() }
        overlayView.onCycleMode = { [weak self] in self?.cycleDisplayMode() }
        overlayView.onAdjustFont = { [weak self] delta in self?.adjustFont(delta) }
        overlayView.onCycleOpacity = { [weak self] in self?.cycleOpacity() }
        overlayView.onLockClickThrough = { [weak self] in
            guard let self else { return }
            self.setClickThroughLocked(!self.isClickThroughLocked)
        }
        overlayView.onQuit = { NSApplication.shared.terminate(nil) }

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
            translateEnabled: translateEnabled
        )
        audioTap.start()
    }

    private func handleWorkerEvent(_ event: WorkerEvent) {
        switch event.type {
        case "ready":
            if let inst = event.translateInstalled { translateInstalled = inst }
            if let en = event.translateEnabled { translateEnabled = en }
            if let stt = event.sttModel { sttModel = stt }
            overlayView.setTranslateState(enabled: translateEnabled, installed: translateInstalled)
            refreshMenuStates()
            if entries.isEmpty {
                let trNote = translateInstalled
                    ? (translateEnabled ? "번역 ON (TranslateGemma 4B)" : "번역 OFF")
                    : "원문 모드 (TranslateGemma 미설치)"
                showStatusBanner("실시간 자막 준비 완료 (\(sttModel))", secondary: "\(trNote) · 위아래로 펼치면 과거 턴도 함께 표시됩니다")
            }

        case "state":
            if let inst = event.translateInstalled { translateInstalled = inst }
            if let en = event.translateEnabled { translateEnabled = en }
            if let stt = event.sttModel { sttModel = stt }
            if let lang = event.language { language = lang }
            overlayView.setTranslateState(enabled: translateEnabled, installed: translateInstalled)
            overlayView.setLanguageSelection(language)
            refreshMenuStates()

        case "activity":
            overlayView.setSpeaking(event.speaking)

        case "subtitle":
            if let idx = entries.lastIndex(where: { $0.id == event.utteranceId }) {
                entries[idx].original = event.text
                entries[idx].isPartial = !event.isFinal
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
        worker.sendControl(["cmd": "set_language", "language": lang])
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
    }

    private func cycleOpacity() {
        opacityIndex = (opacityIndex + 1) % opacitySteps.count
        defaults.set(opacityIndex, forKey: "opacityIndex")
        overlayView.applyBackgroundAlpha(opacitySteps[opacityIndex])
    }

    private func setClickThroughLocked(_ locked: Bool) {
        isClickThroughLocked = locked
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
    @objc private func menuToggleLock() { setClickThroughLocked(!isClickThroughLocked) }
    @objc private func menuToggleTranslate() { toggleTranslate() }

    @objc private func menuClearHistory() {
        entries.removeAll()
        worker.sendControl(["cmd": "clear"])
        showStatusBanner("자막 기록을 비웠습니다", secondary: "새 발화가 감지되면 표시됩니다")
    }

    @objc private func menuSelectNano() {
        sttModel = "cohere-nano"
        defaults.set(sttModel, forKey: "sttModel")
        worker.sendControl(["cmd": "set_stt_model", "model": sttModel])
        refreshMenuStates()
    }

    @objc private func menuSelect2B() {
        sttModel = "cohere-2b"
        defaults.set(sttModel, forKey: "sttModel")
        worker.sendControl(["cmd": "set_stt_model", "model": sttModel])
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
