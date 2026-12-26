import AppKit

struct SettingsSnapshot {
    let systemRamGB: Int
    let isLowMemoryMac: Bool
    let autoPresetEnabled: Bool
    let sourceLanguage: String
    let targetLanguage: String
    let sttModel: String
    let translateModel: String
    let installedSttModels: Set<String>
    let installedTranslateModels: Set<String>
    let performanceProfile: String
    let segmentationMode: String
    let fontSize: CGFloat
    let translateEnabled: Bool
}

@MainActor
final class SettingsPopoverViewController: NSViewController {
    private static let sourceLanguages: [(code: String, title: String)] = [
        ("auto", "자동 감지 (AUTO)"),
        ("en", "영어 (EN)"),
        ("ja", "일본어 (JA)"),
        ("ko", "한국어 (KO)"),
        ("zh", "중국어 (ZH)"),
        ("es", "스페인어 (ES)"),
        ("fr", "프랑스어 (FR)"),
        ("de", "독일어 (DE)"),
    ]

    private static let targetLanguages: [(code: String, title: String)] = [
        ("ko", "한국어 (KO)"),
        ("en", "영어 (EN)"),
        ("ja", "일본어 (JA)"),
        ("zh", "중국어 (ZH)"),
        ("es", "스페인어 (ES)"),
        ("fr", "프랑스어 (FR)"),
        ("de", "독일어 (DE)"),
    ]

    private static let sttChoices: [(key: String, title: String)] = [
        ("cohere-nano-8bit", "Cohere Nano 8-bit (~542MB · 16GB)"),
        ("cohere-nano", "Cohere Nano BF16 (~900MB · 표준)"),
        ("cohere-2b", "Cohere 2B (~4.0GB · 고정밀)"),
    ]

    private static let translateChoices: [(key: String, title: String)] = [
        ("hy-mt-1.8b", "HY-MT 1.8B (~970MB · 16GB 추천)"),
        ("translategemma-4b", "TranslateGemma 4B (~2.1GB · 고품질)"),
        ("qwen3-1.7b", "Qwen3 1.7B (~1.0GB · Apache-2.0)"),
    ]

    var onToggleAutoPreset: ((Bool) -> Void)?
    var onApplyPreset: ((String) -> Void)?  // "16gb" | "32gb"
    var onSelectSourceLanguage: ((String) -> Void)?
    var onSelectTargetLanguage: ((String) -> Void)?
    var onSelectSttModel: ((String) -> Void)?
    var onSelectTranslateModel: ((String) -> Void)?
    var onSelectSegmentationMode: ((String) -> Void)?  // "sentence" | "fast"
    var onSelectPerformanceProfile: ((String) -> Void)?  // "standard" | "eco"
    var onAdjustFont: ((CGFloat) -> Void)?
    var onCycleOpacity: (() -> Void)?
    var onClearHistory: (() -> Void)?
    var onOpenModels: (() -> Void)?

    private var isSyncing = false

    private let hardwareLabel = NSTextField(labelWithString: "")
    private let autoPresetCheck = NSButton(checkboxWithTitle: "16GB 이하 경량 프리셋 자동 선택", target: nil, action: nil)
    private let presetSegment = NSSegmentedControl(labels: ["16GB 초경량 (~1.8GB)", "32GB 고품질 (~3.6GB)"], trackingMode: .selectOne, target: nil, action: nil)

    private let sourceLangPopup = NSPopUpButton()
    private let targetLangPopup = NSPopUpButton()

    private let sttPopup = NSPopUpButton()
    private let translatePopup = NSPopUpButton()

    private let segmentationSegment = NSSegmentedControl(labels: ["문장 완성 우선", "빠른 반응"], trackingMode: .selectOne, target: nil, action: nil)
    private let profileSegment = NSSegmentedControl(labels: ["표준", "절전 (16GB)"], trackingMode: .selectOne, target: nil, action: nil)

    private let fontValueLabel = NSTextField(labelWithString: "24pt")
    private var pendingSnapshot: SettingsSnapshot?

    override func loadView() {
        let root = NSVisualEffectView(frame: NSRect(x: 0, y: 0, width: 344, height: 420))
        root.material = .hudWindow
        root.blendingMode = .behindWindow
        root.state = .active
        root.appearance = NSAppearance(named: .darkAqua)

        let stack = NSStackView()
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 10
        stack.edgeInsets = NSEdgeInsets(top: 14, left: 16, bottom: 14, right: 16)
        stack.translatesAutoresizingMaskIntoConstraints = false
        root.addSubview(stack)

        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            stack.topAnchor.constraint(equalTo: root.topAnchor),
            stack.bottomAnchor.constraint(equalTo: root.bottomAnchor),
            root.widthAnchor.constraint(equalToConstant: 344),
        ])

        // Header
        let headerRow = NSStackView()
        headerRow.orientation = .horizontal
        headerRow.alignment = .centerY
        headerRow.distribution = .fill
        let titleLabel = NSTextField(labelWithString: "GhostSub 설정")
        titleLabel.font = NSFont.systemFont(ofSize: 13.5, weight: .bold)
        titleLabel.textColor = .white

        hardwareLabel.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        hardwareLabel.textColor = NSColor(calibratedWhite: 0.72, alpha: 1.0)
        hardwareLabel.alignment = .right
        let spacer = NSView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        headerRow.addArrangedSubview(titleLabel)
        headerRow.addArrangedSubview(spacer)
        headerRow.addArrangedSubview(hardwareLabel)
        stack.addArrangedSubview(headerRow)
        headerRow.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -32).isActive = true

        stack.addArrangedSubview(makeDivider(in: stack))

        // Section 1: Preset
        stack.addArrangedSubview(makeSectionTitle("프리셋"))

        autoPresetCheck.font = NSFont.systemFont(ofSize: 12, weight: .regular)
        autoPresetCheck.target = self
        autoPresetCheck.action = #selector(handleAutoPreset)
        stack.addArrangedSubview(autoPresetCheck)

        presetSegment.controlSize = .small
        presetSegment.segmentStyle = .rounded
        presetSegment.target = self
        presetSegment.action = #selector(handlePresetSegment)
        stack.addArrangedSubview(presetSegment)
        presetSegment.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -32).isActive = true

        stack.addArrangedSubview(makeDivider(in: stack))

        // Section 2: Languages
        stack.addArrangedSubview(makeSectionTitle("언어 (입력 → 출력)"))
        configurePopup(sourceLangPopup, titles: Self.sourceLanguages.map(\.title), action: #selector(handleSourceLanguage))
        configurePopup(targetLangPopup, titles: Self.targetLanguages.map(\.title), action: #selector(handleTargetLanguage))
        stack.addArrangedSubview(makeLabeledRow(label: "원문 언어", control: sourceLangPopup, stack: stack))
        stack.addArrangedSubview(makeLabeledRow(label: "출력 언어", control: targetLangPopup, stack: stack))

        stack.addArrangedSubview(makeDivider(in: stack))

        // Section 3: Models
        stack.addArrangedSubview(makeSectionTitle("로컬 MLX 모델"))
        configurePopup(sttPopup, titles: Self.sttChoices.map(\.title), action: #selector(handleSttModel))
        configurePopup(translatePopup, titles: Self.translateChoices.map(\.title), action: #selector(handleTranslateModel))
        stack.addArrangedSubview(makeLabeledRow(label: "음성 인식", control: sttPopup, stack: stack))
        stack.addArrangedSubview(makeLabeledRow(label: "번역 모델", control: translatePopup, stack: stack))

        stack.addArrangedSubview(makeDivider(in: stack))

        // Section 4: Segmentation & Performance
        stack.addArrangedSubview(makeSectionTitle("번역 호흡 · 성능"))
        segmentationSegment.controlSize = .small
        segmentationSegment.segmentStyle = .rounded
        segmentationSegment.target = self
        segmentationSegment.action = #selector(handleSegmentationMode)
        stack.addArrangedSubview(makeLabeledRow(label: "문장 방식", control: segmentationSegment, stack: stack))

        profileSegment.controlSize = .small
        profileSegment.segmentStyle = .rounded
        profileSegment.target = self
        profileSegment.action = #selector(handlePerformanceProfile)
        stack.addArrangedSubview(makeLabeledRow(label: "성능 모드", control: profileSegment, stack: stack))

        stack.addArrangedSubview(makeDivider(in: stack))

        // Section 5: Display & Utilities
        let displayRow = NSStackView()
        displayRow.orientation = .horizontal
        displayRow.alignment = .centerY
        displayRow.spacing = 6

        let fontLabel = NSTextField(labelWithString: "글자")
        fontLabel.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        fontLabel.textColor = NSColor(calibratedWhite: 0.82, alpha: 1.0)

        let fontDownBtn = makeSmallButton("A-", action: #selector(handleFontDown))
        fontValueLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .semibold)
        fontValueLabel.textColor = .white
        fontValueLabel.alignment = .center
        fontValueLabel.widthAnchor.constraint(equalToConstant: 34).isActive = true
        let fontUpBtn = makeSmallButton("A+", action: #selector(handleFontUp))
        let bgBtn = makeSmallButton("배경", action: #selector(handleOpacity))
        let clearBtn = makeSmallButton("기록 비우기", action: #selector(handleClearHistory))
        let modelsBtn = makeSmallButton("~/Models", action: #selector(handleOpenModels))

        let flex = NSView()
        flex.setContentHuggingPriority(.defaultLow, for: .horizontal)
        for v in [fontLabel, fontDownBtn, fontValueLabel, fontUpBtn, bgBtn, flex, clearBtn, modelsBtn] {
            displayRow.addArrangedSubview(v)
        }
        stack.addArrangedSubview(displayRow)
        displayRow.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -32).isActive = true

        self.view = root
        if let snap = pendingSnapshot {
            apply(snap)
        }
    }

    func apply(_ snap: SettingsSnapshot) {
        pendingSnapshot = snap
        guard isViewLoaded else { return }

        isSyncing = true
        defer { isSyncing = false }

        let rec = snap.isLowMemoryMac ? "16GB 추천" : "표준 권장"
        hardwareLabel.stringValue = "\(snap.systemRamGB) GB RAM · \(rec)"
        autoPresetCheck.state = snap.autoPresetEnabled ? .on : .off

        let is16 = (snap.sttModel == "cohere-nano-8bit" && snap.translateModel == "hy-mt-1.8b" && snap.performanceProfile == "eco")
        let is32 = (snap.sttModel == "cohere-nano" && snap.translateModel == "translategemma-4b" && snap.performanceProfile == "standard")
        if is16 {
            presetSegment.selectedSegment = 0
        } else if is32 {
            presetSegment.selectedSegment = 1
        } else {
            presetSegment.selectedSegment = -1
        }

        if let idx = Self.sourceLanguages.firstIndex(where: { $0.code == snap.sourceLanguage }) {
            sourceLangPopup.selectItem(at: idx)
        }
        if let idx = Self.targetLanguages.firstIndex(where: { $0.code == snap.targetLanguage }) {
            targetLangPopup.selectItem(at: idx)
        }

        // Update model titles with installation indicators
        for (idx, item) in Self.sttChoices.enumerated() {
            let installed = snap.installedSttModels.isEmpty || snap.installedSttModels.contains(item.key)
            sttPopup.item(at: idx)?.title = installed ? item.title : "\(item.title) [미설치]"
        }
        if let idx = Self.sttChoices.firstIndex(where: { $0.key == snap.sttModel }) {
            sttPopup.selectItem(at: idx)
        }

        for (idx, item) in Self.translateChoices.enumerated() {
            let installed = snap.installedTranslateModels.isEmpty || snap.installedTranslateModels.contains(item.key)
            translatePopup.item(at: idx)?.title = installed ? item.title : "\(item.title) [미설치]"
        }
        if let idx = Self.translateChoices.firstIndex(where: { $0.key == snap.translateModel }) {
            translatePopup.selectItem(at: idx)
        }

        segmentationSegment.selectedSegment = (snap.segmentationMode == "fast") ? 1 : 0
        profileSegment.selectedSegment = (snap.performanceProfile == "eco") ? 1 : 0
        fontValueLabel.stringValue = "\(Int(snap.fontSize.rounded()))pt"
    }

    // MARK: - Helpers

    private func makeSectionTitle(_ text: String) -> NSTextField {
        let lbl = NSTextField(labelWithString: text)
        lbl.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
        lbl.textColor = NSColor(calibratedWhite: 0.65, alpha: 1.0)
        return lbl
    }

    private func makeDivider(in stack: NSStackView) -> NSView {
        let line = NSView()
        line.wantsLayer = true
        line.layer?.backgroundColor = NSColor.white.withAlphaComponent(0.12).cgColor
        line.translatesAutoresizingMaskIntoConstraints = false
        line.heightAnchor.constraint(equalToConstant: 1).isActive = true
        line.widthAnchor.constraint(equalToConstant: 312).isActive = true
        return line
    }

    private func configurePopup(_ popup: NSPopUpButton, titles: [String], action: Selector) {
        popup.controlSize = .small
        popup.font = NSFont.systemFont(ofSize: 11.5, weight: .medium)
        popup.removeAllItems()
        popup.addItems(withTitles: titles)
        popup.target = self
        popup.action = action
    }

    private func makeLabeledRow(label: String, control: NSView, stack: NSStackView) -> NSStackView {
        let row = NSStackView()
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 8

        let lbl = NSTextField(labelWithString: label)
        lbl.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        lbl.textColor = NSColor(calibratedWhite: 0.88, alpha: 1.0)
        lbl.widthAnchor.constraint(equalToConstant: 64).isActive = true

        control.setContentHuggingPriority(.defaultLow, for: .horizontal)
        row.addArrangedSubview(lbl)
        row.addArrangedSubview(control)
        row.widthAnchor.constraint(equalToConstant: 312).isActive = true
        return row
    }

    private func makeSmallButton(_ title: String, action: Selector) -> NSButton {
        let btn = NSButton(title: title, target: self, action: action)
        btn.bezelStyle = .rounded
        btn.controlSize = .small
        btn.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        return btn
    }

    // MARK: - Actions

    @objc private func handleAutoPreset() {
        guard !isSyncing else { return }
        onToggleAutoPreset?(autoPresetCheck.state == .on)
    }

    @objc private func handlePresetSegment() {
        guard !isSyncing else { return }
        if presetSegment.selectedSegment == 0 {
            onApplyPreset?("16gb")
        } else if presetSegment.selectedSegment == 1 {
            onApplyPreset?("32gb")
        }
    }

    @objc private func handleSourceLanguage() {
        guard !isSyncing else { return }
        let idx = sourceLangPopup.indexOfSelectedItem
        if idx >= 0 && idx < Self.sourceLanguages.count {
            onSelectSourceLanguage?(Self.sourceLanguages[idx].code)
        }
    }

    @objc private func handleTargetLanguage() {
        guard !isSyncing else { return }
        let idx = targetLangPopup.indexOfSelectedItem
        if idx >= 0 && idx < Self.targetLanguages.count {
            onSelectTargetLanguage?(Self.targetLanguages[idx].code)
        }
    }

    @objc private func handleSttModel() {
        guard !isSyncing else { return }
        let idx = sttPopup.indexOfSelectedItem
        if idx >= 0 && idx < Self.sttChoices.count {
            onSelectSttModel?(Self.sttChoices[idx].key)
        }
    }

    @objc private func handleTranslateModel() {
        guard !isSyncing else { return }
        let idx = translatePopup.indexOfSelectedItem
        if idx >= 0 && idx < Self.translateChoices.count {
            onSelectTranslateModel?(Self.translateChoices[idx].key)
        }
    }

    @objc private func handleSegmentationMode() {
        guard !isSyncing else { return }
        let mode = (segmentationSegment.selectedSegment == 1) ? "fast" : "sentence"
        onSelectSegmentationMode?(mode)
    }

    @objc private func handlePerformanceProfile() {
        guard !isSyncing else { return }
        let prof = (profileSegment.selectedSegment == 1) ? "eco" : "standard"
        onSelectPerformanceProfile?(prof)
    }

    @objc private func handleFontDown() { onAdjustFont?(-2) }
    @objc private func handleFontUp() { onAdjustFont?(+2) }
    @objc private func handleOpacity() { onCycleOpacity?() }
    @objc private func handleClearHistory() { onClearHistory?() }
    @objc private func handleOpenModels() { onOpenModels?() }
}
