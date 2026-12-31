import AppKit

enum SubtitleDisplayMode: String, CaseIterable {
    case dual = "dual"
    case translationOnly = "translation"
    case originalOnly = "original"

    var shortLabel: String {
        switch self {
        case .dual: return "병기"
        case .translationOnly: return "번역만"
        case .originalOnly: return "원문만"
        }
    }

    func next() -> SubtitleDisplayMode {
        switch self {
        case .dual: return .translationOnly
        case .translationOnly: return .originalOnly
        case .originalOnly: return .dual
        }
    }
}

struct SubtitleEntry {
    let id: Int
    var original: String
    var translation: String
    var isPartial: Bool
}

struct RenderedRow {
    let id: Int
    let primary: String
    let secondary: String
    let isPartial: Bool
}

/// Borderless, resizable, draggable floating overlay panel modeled after YouTube captions.
final class SubtitlePanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

/// Tiny clickable floating unlock pill shown at the top-right corner while the main subtitle
/// panel is in click-through locked mode, so the user can always unlock directly in place.
final class UnlockPillPanel: NSPanel {
    private let button = NSButton()
    private var trackingAreaRef: NSTrackingArea?
    var onUnlock: (() -> Void)?

    init() {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 26, height: 26),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        isFloatingPanel = true
        level = .floating
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        isOpaque = false
        backgroundColor = .clear
        hasShadow = true
        ignoresMouseEvents = false

        let container = NSView(frame: NSRect(x: 0, y: 0, width: 26, height: 26))
        container.wantsLayer = true
        container.layer?.cornerRadius = 13
        container.layer?.backgroundColor = NSColor(calibratedRed: 0.95, green: 0.55, blue: 0.12, alpha: 0.88).cgColor
        container.layer?.borderColor = NSColor.white.withAlphaComponent(0.35).cgColor
        container.layer?.borderWidth = 1.0

        button.frame = container.bounds
        button.bezelStyle = .rounded
        button.isBordered = false
        button.toolTip = "클릭하여 잠금 해제"
        button.target = self
        button.action = #selector(handleUnlock)
        let cfg = NSImage.SymbolConfiguration(pointSize: 12, weight: .bold)
        if let img = NSImage(systemSymbolName: "lock.fill", accessibilityDescription: "잠금 해제")?.withSymbolConfiguration(cfg) {
            img.isTemplate = true
            button.image = img
            button.imagePosition = .imageOnly
            button.contentTintColor = .white
            button.title = ""
        } else {
            button.title = "🔒"
        }

        container.addSubview(button)
        contentView = container
        alphaValue = 0.55

        let area = NSTrackingArea(
            rect: container.bounds,
            options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        container.addTrackingArea(area)
        trackingAreaRef = area
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    override func mouseEntered(with event: NSEvent) {
        animator().alphaValue = 1.0
    }

    override func mouseExited(with event: NSEvent) {
        animator().alphaValue = 0.55
    }

    func positionAtTopRight(of hostFrame: NSRect) {
        let size = frame.size
        let origin = NSPoint(
            x: hostFrame.maxX - size.width - 8,
            y: hostFrame.maxY - size.height - 6
        )
        setFrameOrigin(origin)
    }

    @objc private func handleUnlock() {
        onUnlock?()
    }
}

private final class FlippedView: NSView {
    override var isFlipped: Bool { true }
}

/// Transparent NSScrollView that supports smooth wheel/trackpad scrolling while preserving
/// click-and-drag anywhere on the subtitle bar to move the floating panel.
private final class DraggableScrollView: NSScrollView {
    override func mouseDown(with event: NSEvent) {
        window?.performDrag(with: event)
    }
}

private extension NSView {
    /// Tells a click from a drag. Moving more than 3 pt drags the panel as before and returns false.
    func isClick(startingWith event: NSEvent) -> Bool {
        guard let window else { return false }
        while let next = window.nextEvent(matching: [.leftMouseUp, .leftMouseDragged]) {
            if next.type == .leftMouseUp { return true }
            let dx = next.locationInWindow.x - event.locationInWindow.x
            let dy = next.locationInWindow.y - event.locationInWindow.y
            if dx * dx + dy * dy > 9 {
                window.performDrag(with: event)
                return false
            }
        }
        return false
    }
}

/// One held subtitle, shown above the live rows with the original and its translation side by side.
/// It keeps its own copy of the text, so it stays after the line leaves the 100-turn history.
final class PinnedLineView: NSView {
    private let originalLabel = NSTextField(wrappingLabelWithString: "")
    private let translationLabel = NSTextField(wrappingLabelWithString: "")
    private let divider = NSView()
    private let releaseBtn = NSButton()
    private var translation = ""
    var fontSize: CGFloat = 24 { didSet { applyFont() } }
    var onRelease: (() -> Void)?

    override init(frame: NSRect) {
        super.init(frame: frame)
        wantsLayer = true
        layer?.cornerRadius = 9
        layer?.backgroundColor = NSColor.white.withAlphaComponent(0.13).cgColor
        for label in [originalLabel, translationLabel] {
            label.isSelectable = true  // Held so it can be read and copied
            label.drawsBackground = false
            label.lineBreakMode = .byWordWrapping
            label.maximumNumberOfLines = 0
            addSubview(label)
        }
        originalLabel.textColor = NSColor(calibratedWhite: 0.88, alpha: 1)
        translationLabel.textColor = .white
        divider.wantsLayer = true
        divider.layer?.backgroundColor = NSColor.white.withAlphaComponent(0.25).cgColor
        addSubview(divider)

        releaseBtn.isBordered = false
        releaseBtn.image = NSImage(systemSymbolName: "pin.slash.fill", accessibilityDescription: "붙잡은 자막 놓기")
        releaseBtn.contentTintColor = NSColor.white.withAlphaComponent(0.8)
        releaseBtn.toolTip = "붙잡은 자막 놓기"
        releaseBtn.target = self
        releaseBtn.action = #selector(releaseClicked)
        addSubview(releaseBtn)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) not supported")
    }

    @objc private func releaseClicked() { onRelease?() }

    func set(original: String, translation: String, fontSize: CGFloat) {
        self.translation = translation
        originalLabel.stringValue = original
        translationLabel.stringValue = translation
        translationLabel.isHidden = translation.isEmpty
        divider.isHidden = translation.isEmpty
        self.fontSize = fontSize
    }

    private func applyFont() {
        let size = max(13, round(fontSize * 0.72))
        originalLabel.font = .systemFont(ofSize: size, weight: .medium)
        translationLabel.font = .systemFont(ofSize: size, weight: .semibold)
        needsLayout = true
    }

    private let pad: CGFloat = 11, gap: CGFloat = 12, button: CGFloat = 22

    /// Side by side when both columns stay readable, stacked on a narrow panel.
    private func frames(width: CGFloat) -> (NSRect, NSRect, NSRect, CGFloat) {
        let inner = max(120, width - pad * 2 - button - 4)
        let height = { (label: NSTextField, w: CGFloat) -> CGFloat in
            ceil(label.cell?.cellSize(forBounds: NSRect(x: 0, y: 0, width: w, height: 10_000)).height ?? 0)
        }
        if translation.isEmpty {
            let h = height(originalLabel, inner)
            return (NSRect(x: pad, y: 7, width: inner, height: h), .zero, .zero, h + 14)
        }
        if width < 440 {
            let h1 = height(originalLabel, inner), h2 = height(translationLabel, inner)
            return (NSRect(x: pad, y: 7, width: inner, height: h1), NSRect(x: pad, y: 7 + h1 + 9, width: inner, height: h2),
                    NSRect(x: pad, y: 7 + h1 + 4, width: inner, height: 1), h1 + h2 + 23)
        }
        let col = floor((inner - gap * 2) / 2)
        let h1 = height(originalLabel, col), h2 = height(translationLabel, col), h = max(h1, h2)
        return (NSRect(x: pad, y: 7, width: col, height: h1), NSRect(x: pad + col + gap * 2, y: 7, width: col, height: h2),
                NSRect(x: pad + col + gap, y: 9, width: 1, height: h - 4), h + 14)
    }

    override var isFlipped: Bool { true }

    func height(for width: CGFloat) -> CGFloat { frames(width: width).3 }

    override func layout() {
        super.layout()
        let (a, b, line, _) = frames(width: bounds.width)
        originalLabel.frame = a
        translationLabel.frame = b
        divider.frame = line
        releaseBtn.frame = NSRect(x: bounds.width - button - 6, y: 5, width: button, height: button)
    }
}

private final class TurnRowView: NSView {
    let entryId: Int
    var onClick: ((Int) -> Void)?
    let separator = NSView()
    let primaryLabel = NSTextField(wrappingLabelWithString: "")
    let secondaryLabel = NSTextField(wrappingLabelWithString: "")
    private let stack = NSStackView()

    init(entryId: Int) {
        self.entryId = entryId
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false

        separator.wantsLayer = true
        separator.layer?.backgroundColor = NSColor.white.withAlphaComponent(0.10).cgColor
        separator.translatesAutoresizingMaskIntoConstraints = false

        let shadow = NSShadow()
        shadow.shadowColor = NSColor.black.withAlphaComponent(0.92)
        shadow.shadowOffset = NSSize(width: 0, height: -1)
        shadow.shadowBlurRadius = 3

        for label in [primaryLabel, secondaryLabel] {
            label.alignment = .center
            label.isEditable = false
            label.isSelectable = false
            label.drawsBackground = false
            label.isBezeled = false
            label.lineBreakMode = .byWordWrapping
            label.maximumNumberOfLines = 0
            label.shadow = shadow
            label.translatesAutoresizingMaskIntoConstraints = false
            label.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        }

        stack.orientation = .vertical
        stack.alignment = .centerX
        stack.spacing = 2
        stack.translatesAutoresizingMaskIntoConstraints = false
        stack.addArrangedSubview(separator)
        stack.addArrangedSubview(primaryLabel)
        stack.addArrangedSubview(secondaryLabel)
        stack.setCustomSpacing(7, after: separator)
        addSubview(stack)

        NSLayoutConstraint.activate([
            separator.heightAnchor.constraint(equalToConstant: 1),
            separator.widthAnchor.constraint(equalTo: widthAnchor, multiplier: 0.42),

            stack.leadingAnchor.constraint(equalTo: leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: trailingAnchor),
            stack.topAnchor.constraint(equalTo: topAnchor),
            stack.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) not supported")
    }

    // The row takes the click itself. A drag still moves the panel, and the first click works while another app is active.
    override func hitTest(_ point: NSPoint) -> NSView? { super.hitTest(point) == nil ? nil : self }
    override var mouseDownCanMoveWindow: Bool { false }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func resetCursorRects() { if onClick != nil { addCursorRect(bounds, cursor: .pointingHand) } }
    override func mouseDown(with event: NSEvent) {
        if isClick(startingWith: event) { onClick?(entryId) }
    }

    func update(
        primary: String,
        secondary: String,
        fontSize: CGFloat,
        ageIndex: Int,
        isPartial: Bool,
        showSeparator: Bool,
        maxWidth: CGFloat
    ) {
        separator.isHidden = !showSeparator

        let isLatest = (ageIndex == 0)
        let primarySize = isLatest ? fontSize : max(13, round(fontSize * 0.86))
        let secondarySize = isLatest
            ? max(12, round(fontSize * 0.66))
            : max(11, round(fontSize * 0.58))

        let ageAlpha: CGFloat
        switch ageIndex {
        case 0: ageAlpha = isPartial ? 0.78 : 1.0
        case 1: ageAlpha = 0.76
        case 2: ageAlpha = 0.64
        default: ageAlpha = 0.56
        }

        primaryLabel.preferredMaxLayoutWidth = maxWidth
        primaryLabel.font = NSFont.systemFont(ofSize: primarySize, weight: isLatest ? .bold : .semibold)
        primaryLabel.textColor = NSColor.white.withAlphaComponent(ageAlpha)
        if primaryLabel.stringValue != primary {
            primaryLabel.stringValue = primary
        }

        secondaryLabel.preferredMaxLayoutWidth = maxWidth
        secondaryLabel.font = NSFont.systemFont(ofSize: secondarySize, weight: .medium)
        secondaryLabel.textColor = NSColor(calibratedWhite: 0.84, alpha: ageAlpha * 0.86)
        if secondaryLabel.stringValue != secondary {
            secondaryLabel.stringValue = secondary
        }
        secondaryLabel.isHidden = secondary.isEmpty
    }
}

final class SubtitleOverlayView: NSView {
    private let bgLayer = CALayer()
    private let closeBtn = NSButton()
    private let toolbarStack = NSStackView()
    private let statusDot = NSView()
    private let pauseBtn = NSButton()
    private let langPopup = NSPopUpButton()
    private let langArrowLabel = NSTextField(labelWithString: "→")
    private let targetLangPopup = NSPopUpButton()
    private let translateBtn = NSButton()
    private let modeBtn = NSButton()
    private let settingsBtn = NSButton()
    private let lockBtn = NSButton()

    private let scrollView = DraggableScrollView()
    private let documentView = FlippedView()
    private let turnsStack = NSStackView()
    private var docMinHeightConstraint: NSLayoutConstraint?

    private let pinnedView = PinnedLineView()
    private var pinnedHeight: NSLayoutConstraint?
    private(set) var pinnedExtra: CGFloat = 0
    private let jumpLatestBtn = NSButton()
    private let resizeHint = NSTextField(labelWithString: "⋱")

    private var trackingAreaRef: NSTrackingArea?

    var onTogglePause: (() -> Void)?
    var onSelectLanguage: ((String) -> Void)?
    var onSelectTargetLanguage: ((String) -> Void)?
    var onToggleTranslate: (() -> Void)?
    var onCycleMode: (() -> Void)?
    var onToggleSettings: ((NSView) -> Void)?
    var onLockClickThrough: (() -> Void)?
    var onQuit: (() -> Void)?
    var onPickLine: ((Int) -> Void)?
    var onReleaseLine: (() -> Void)?
    /// The held line needs this much more height than before. The panel grows upward so the live rows keep their place.
    var onPinnedResize: ((CGFloat) -> Void)?

    private var currentFontSize: CGFloat = 24
    private var currentBgAlpha: CGFloat = 0.72
    private var isPausedState = false
    private var isLockedState = false
    private var isSettingsPopoverOpen = false

    private var renderedRows: [RenderedRow] = []
    private var rowViewsById: [Int: TurnRowView] = [:]
    private var orderedIds: [Int] = []
    private var lastLayoutWidth: CGFloat = 0
    private var lastLayoutHeight: CGFloat = 0
    private var userScrolledUp: Bool = false

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        setupAppearance()
        setupToolbar()
        setupScrollableTurns()
        updateBanner(primary: "GhostSub 준비 중...", secondary: "드래그 이동 · 휠/트랙패드 스크롤로 과거 자막 확인")
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) not supported")
    }

    override func layout() {
        super.layout()
        bgLayer.frame = bounds
        let scrollHeight = max(44, scrollView.contentSize.height)
        docMinHeightConstraint?.constant = scrollHeight

        let widthChanged = abs(bounds.width - lastLayoutWidth) > 2
        let heightChanged = abs(bounds.height - lastLayoutHeight) > 2
        if widthChanged || heightChanged {
            lastLayoutWidth = bounds.width
            lastLayoutHeight = bounds.height
            if widthChanged {
                refreshRowStylesAndContent()
                // The held line may resize the panel, which must not happen inside a layout pass
                DispatchQueue.main.async { [weak self] in self?.fitPinned() }
            }
            if !userScrolledUp {
                scrollToBottom()
            }
        }
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let existing = trackingAreaRef {
            removeTrackingArea(existing)
        }
        let area = NSTrackingArea(
            rect: bounds,
            options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        trackingAreaRef = area
    }

    override func mouseEntered(with event: NSEvent) {
        guard !isLockedState else { return }
        setHoverChromeVisible(true)
    }

    override func mouseExited(with event: NSEvent) {
        guard !isSettingsPopoverOpen else { return }
        setHoverChromeVisible(false)
    }

    func setSettingsPopoverOpen(_ open: Bool) {
        isSettingsPopoverOpen = open
        settingsBtn.layer?.backgroundColor = (
            open
                ? NSColor.systemBlue.withAlphaComponent(0.75)
                : NSColor(calibratedWhite: 1.0, alpha: 0.16)
        ).cgColor
        if open {
            setHoverChromeVisible(true)
        } else if !isLockedState {
            // Hide chrome smoothly if pointer is already outside bounds
            if let win = window {
                let mouseInWin = win.mouseLocationOutsideOfEventStream
                let localPt = convert(mouseInWin, from: nil)
                if !bounds.contains(localPt) {
                    setHoverChromeVisible(false)
                }
            }
        }
    }

    func setLocked(_ locked: Bool) {
        isLockedState = locked
        let cfg = NSImage.SymbolConfiguration(pointSize: 11, weight: .semibold)
        let symbol = locked ? "lock.fill" : "lock.open.fill"
        let tip = locked ? "잠금 상태 (우측 상단 잠금 아이콘으로 해제)" : "클릭 통과 잠금 (유튜브 버튼 클릭)"
        if let img = NSImage(systemSymbolName: symbol, accessibilityDescription: tip)?.withSymbolConfiguration(cfg) {
            img.isTemplate = true
            lockBtn.image = img
        }
        lockBtn.toolTip = tip
        lockBtn.layer?.backgroundColor = (
            locked
                ? NSColor.systemOrange.withAlphaComponent(0.75)
                : NSColor(calibratedWhite: 1.0, alpha: 0.16)
        ).cgColor
        if locked {
            setHoverChromeVisible(false)
        }
    }

    private func setHoverChromeVisible(_ visible: Bool) {
        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.16
            closeBtn.animator().alphaValue = visible ? 1.0 : 0.0
            toolbarStack.animator().alphaValue = visible ? 1.0 : 0.0
            resizeHint.animator().alphaValue = visible ? 0.65 : 0.0
        }
    }

    private func setupAppearance() {
        bgLayer.cornerRadius = 14
        bgLayer.backgroundColor = NSColor(calibratedWhite: 0.06, alpha: currentBgAlpha).cgColor
        bgLayer.borderColor = NSColor(calibratedWhite: 1.0, alpha: 0.14).cgColor
        bgLayer.borderWidth = 1.0
        layer?.addSublayer(bgLayer)
    }

    private func styleMiniButton(_ btn: NSButton, title: String, action: Selector) {
        btn.title = title
        btn.bezelStyle = .rounded
        btn.isBordered = false
        btn.wantsLayer = true
        btn.layer?.backgroundColor = NSColor(calibratedWhite: 1.0, alpha: 0.14).cgColor
        btn.layer?.cornerRadius = 6
        btn.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
        btn.contentTintColor = .white
        btn.attributedTitle = NSAttributedString(
            string: " \(title) ",
            attributes: [
                .foregroundColor: NSColor.white,
                .font: NSFont.systemFont(ofSize: 11, weight: .semibold),
            ]
        )
        btn.target = self
        btn.action = action
    }

    private func setButtonTitle(_ btn: NSButton, title: String, accent: NSColor? = nil) {
        btn.attributedTitle = NSAttributedString(
            string: " \(title) ",
            attributes: [
                .foregroundColor: NSColor.white,
                .font: NSFont.systemFont(ofSize: 11, weight: .semibold),
            ]
        )
        if let accent {
            btn.layer?.backgroundColor = accent.cgColor
        } else {
            btn.layer?.backgroundColor = NSColor(calibratedWhite: 1.0, alpha: 0.14).cgColor
        }
    }

    private func styleIconButton(
        _ btn: NSButton,
        symbolName: String,
        fallbackTitle: String,
        tooltip: String,
        cornerRadius: CGFloat,
        bgColor: NSColor,
        action: Selector
    ) {
        btn.bezelStyle = .rounded
        btn.isBordered = false
        btn.wantsLayer = true
        btn.layer?.backgroundColor = bgColor.cgColor
        btn.layer?.cornerRadius = cornerRadius
        btn.toolTip = tooltip
        btn.target = self
        btn.action = action

        let cfg = NSImage.SymbolConfiguration(pointSize: 11, weight: .semibold)
        if let img = NSImage(systemSymbolName: symbolName, accessibilityDescription: tooltip)?.withSymbolConfiguration(cfg) {
            img.isTemplate = true
            btn.image = img
            btn.imagePosition = .imageOnly
            btn.contentTintColor = .white
            btn.title = ""
        } else {
            btn.attributedTitle = NSAttributedString(
                string: fallbackTitle,
                attributes: [
                    .foregroundColor: NSColor.white,
                    .font: NSFont.systemFont(ofSize: 11, weight: .bold),
                ]
            )
        }
    }

    private func setupToolbar() {
        styleIconButton(
            closeBtn,
            symbolName: "xmark",
            fallbackTitle: "✕",
            tooltip: "GhostSub 종료",
            cornerRadius: 10,
            bgColor: NSColor(calibratedRed: 0.90, green: 0.28, blue: 0.26, alpha: 0.72),
            action: #selector(handleQuit)
        )
        closeBtn.translatesAutoresizingMaskIntoConstraints = false
        closeBtn.alphaValue = 0.0
        addSubview(closeBtn)

        statusDot.wantsLayer = true
        statusDot.layer?.cornerRadius = 4.5
        statusDot.layer?.backgroundColor = NSColor.systemOrange.cgColor
        statusDot.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            closeBtn.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            closeBtn.topAnchor.constraint(equalTo: topAnchor, constant: 7),
            closeBtn.widthAnchor.constraint(equalToConstant: 20),
            closeBtn.heightAnchor.constraint(equalToConstant: 20),

            statusDot.widthAnchor.constraint(equalToConstant: 9),
            statusDot.heightAnchor.constraint(equalToConstant: 9),
        ])

        styleMiniButton(pauseBtn, title: "일시정지", action: #selector(handlePause))

        langPopup.pullsDown = false
        langPopup.controlSize = .small
        langPopup.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
        langPopup.toolTip = "원문 언어 (음성 인식)"
        langPopup.addItems(withTitles: ["AUTO", "EN", "JA", "KO", "ZH", "ES", "FR", "DE"])
        langPopup.target = self
        langPopup.action = #selector(handleLanguage)

        langArrowLabel.font = NSFont.systemFont(ofSize: 11, weight: .bold)
        langArrowLabel.textColor = NSColor(calibratedWhite: 0.75, alpha: 0.9)

        targetLangPopup.pullsDown = false
        targetLangPopup.controlSize = .small
        targetLangPopup.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
        targetLangPopup.toolTip = "출력 언어 (번역 결과)"
        targetLangPopup.addItems(withTitles: ["KO", "EN", "JA", "ZH", "ES", "FR", "DE"])
        targetLangPopup.target = self
        targetLangPopup.action = #selector(handleTargetLanguage)

        styleMiniButton(translateBtn, title: "번역 ON", action: #selector(handleTranslate))
        styleMiniButton(modeBtn, title: "병기", action: #selector(handleMode))
        styleIconButton(
            settingsBtn,
            symbolName: "gearshape.fill",
            fallbackTitle: "⚙",
            tooltip: "설정 (출력 언어 · 프리셋 · 모델 · 글자 크기)",
            cornerRadius: 6,
            bgColor: NSColor(calibratedWhite: 1.0, alpha: 0.16),
            action: #selector(handleSettings)
        )
        settingsBtn.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            settingsBtn.widthAnchor.constraint(equalToConstant: 24),
            settingsBtn.heightAnchor.constraint(equalToConstant: 20),
        ])

        styleIconButton(
            lockBtn,
            symbolName: "lock.open.fill",
            fallbackTitle: "🔓",
            tooltip: "클릭 통과 잠금 (유튜브 버튼 클릭)",
            cornerRadius: 6,
            bgColor: NSColor(calibratedWhite: 1.0, alpha: 0.16),
            action: #selector(handleLock)
        )
        lockBtn.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            lockBtn.widthAnchor.constraint(equalToConstant: 24),
            lockBtn.heightAnchor.constraint(equalToConstant: 20),
        ])

        toolbarStack.orientation = .horizontal
        toolbarStack.alignment = .centerY
        toolbarStack.spacing = 5
        toolbarStack.translatesAutoresizingMaskIntoConstraints = false
        toolbarStack.alphaValue = 0.0

        for view in [statusDot, pauseBtn, langPopup, langArrowLabel, targetLangPopup, translateBtn, modeBtn, settingsBtn, lockBtn] {
            toolbarStack.addArrangedSubview(view)
        }
        toolbarStack.setCustomSpacing(2, after: langPopup)
        toolbarStack.setCustomSpacing(2, after: langArrowLabel)
        addSubview(toolbarStack)

        let centerX = toolbarStack.centerXAnchor.constraint(equalTo: centerXAnchor)
        centerX.priority = .defaultHigh

        NSLayoutConstraint.activate([
            toolbarStack.topAnchor.constraint(equalTo: topAnchor, constant: 6),
            centerX,
            toolbarStack.leadingAnchor.constraint(greaterThanOrEqualTo: closeBtn.trailingAnchor, constant: 8),
            toolbarStack.trailingAnchor.constraint(lessThanOrEqualTo: trailingAnchor, constant: -10),
            toolbarStack.heightAnchor.constraint(equalToConstant: 22),
        ])
    }

    private func setupScrollableTurns() {
        scrollView.drawsBackground = false
        scrollView.borderType = .noBorder
        scrollView.hasVerticalScroller = true
        scrollView.hasHorizontalScroller = false
        scrollView.autohidesScrollers = true
        scrollView.scrollerStyle = .overlay
        scrollView.translatesAutoresizingMaskIntoConstraints = false
        scrollView.contentView.postsBoundsChangedNotifications = true

        NotificationCenter.default.addObserver(
            self,
            selector: #selector(handleScrollBoundsChanged),
            name: NSView.boundsDidChangeNotification,
            object: scrollView.contentView
        )

        pinnedView.translatesAutoresizingMaskIntoConstraints = false
        pinnedView.isHidden = true
        pinnedView.onRelease = { [weak self] in self?.onReleaseLine?() }
        addSubview(pinnedView)
        let pinnedH = pinnedView.heightAnchor.constraint(equalToConstant: 0)
        pinnedHeight = pinnedH

        documentView.translatesAutoresizingMaskIntoConstraints = false
        turnsStack.orientation = .vertical
        turnsStack.alignment = .centerX
        turnsStack.spacing = 8
        turnsStack.translatesAutoresizingMaskIntoConstraints = false
        documentView.addSubview(turnsStack)
        scrollView.documentView = documentView
        addSubview(scrollView)

        styleMiniButton(jumpLatestBtn, title: "↓ 최신", action: #selector(handleJumpLatest))
        jumpLatestBtn.layer?.backgroundColor = NSColor.systemBlue.withAlphaComponent(0.85).cgColor
        jumpLatestBtn.layer?.cornerRadius = 10
        jumpLatestBtn.translatesAutoresizingMaskIntoConstraints = false
        jumpLatestBtn.isHidden = true
        addSubview(jumpLatestBtn)

        resizeHint.font = NSFont.systemFont(ofSize: 12, weight: .bold)
        resizeHint.textColor = NSColor.white.withAlphaComponent(0.7)
        resizeHint.alphaValue = 0.0
        resizeHint.translatesAutoresizingMaskIntoConstraints = false
        addSubview(resizeHint)

        let minH = documentView.heightAnchor.constraint(greaterThanOrEqualToConstant: 60)
        docMinHeightConstraint = minH

        NSLayoutConstraint.activate([
            scrollView.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 14),
            scrollView.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -14),
            pinnedView.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 12),
            pinnedView.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12),
            pinnedView.topAnchor.constraint(equalTo: toolbarStack.bottomAnchor, constant: 4),
            pinnedH,
            scrollView.topAnchor.constraint(equalTo: pinnedView.bottomAnchor),
            scrollView.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -10),

            documentView.leadingAnchor.constraint(equalTo: scrollView.contentView.leadingAnchor),
            documentView.trailingAnchor.constraint(equalTo: scrollView.contentView.trailingAnchor),
            documentView.topAnchor.constraint(equalTo: scrollView.contentView.topAnchor),
            minH,

            turnsStack.leadingAnchor.constraint(equalTo: documentView.leadingAnchor, constant: 4),
            turnsStack.trailingAnchor.constraint(equalTo: documentView.trailingAnchor, constant: -4),
            turnsStack.topAnchor.constraint(greaterThanOrEqualTo: documentView.topAnchor, constant: 4),
            turnsStack.bottomAnchor.constraint(equalTo: documentView.bottomAnchor, constant: -2),

            jumpLatestBtn.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -22),
            jumpLatestBtn.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -12),
            jumpLatestBtn.heightAnchor.constraint(equalToConstant: 22),

            resizeHint.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -6),
            resizeHint.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -2),
        ])
    }

    @objc private func handleScrollBoundsChanged() {
        let clipBounds = scrollView.contentView.bounds
        let docHeight = documentView.bounds.height
        let distanceFromBottom = docHeight - clipBounds.maxY
        let isNearBottom = distanceFromBottom <= 24
        userScrolledUp = !isNearBottom
        jumpLatestBtn.isHidden = isNearBottom
    }

    @objc private func handleJumpLatest() {
        userScrolledUp = false
        jumpLatestBtn.isHidden = true
        scrollToBottom()
    }

    private func scrollToBottom() {
        documentView.layoutSubtreeIfNeeded()
        let docHeight = documentView.bounds.height
        let visibleHeight = scrollView.contentView.bounds.height
        let targetY = max(0, docHeight - visibleHeight)
        scrollView.contentView.scroll(to: NSPoint(x: 0, y: targetY))
        scrollView.reflectScrolledClipView(scrollView.contentView)
        jumpLatestBtn.isHidden = true
    }

    func applyFontSize(_ size: CGFloat) {
        currentFontSize = max(14, min(52, size))
        refreshRowStylesAndContent()
        if !pinnedView.isHidden {
            pinnedView.fontSize = currentFontSize
            fitPinned()
        }
        if !userScrolledUp { scrollToBottom() }
    }

    func applyBackgroundAlpha(_ alpha: CGFloat) {
        currentBgAlpha = alpha
        bgLayer.backgroundColor = NSColor(calibratedWhite: 0.06, alpha: alpha).cgColor
        bgLayer.borderColor = NSColor(calibratedWhite: 1.0, alpha: alpha > 0.05 ? 0.14 : 0.0).cgColor
    }

    func setLanguageSelection(_ lang: String) {
        let upper = lang.uppercased()
        if let idx = langPopup.itemTitles.firstIndex(of: upper) {
            langPopup.selectItem(at: idx)
        }
    }

    func setTargetLanguageSelection(_ lang: String) {
        let upper = lang.uppercased()
        if let idx = targetLangPopup.itemTitles.firstIndex(of: upper) {
            targetLangPopup.selectItem(at: idx)
        }
    }

    func setPaused(_ paused: Bool) {
        isPausedState = paused
        setButtonTitle(pauseBtn, title: paused ? "재개" : "일시정지", accent: paused ? NSColor.systemOrange.withAlphaComponent(0.65) : nil)
        if paused {
            statusDot.layer?.backgroundColor = NSColor.systemGray.cgColor
        }
    }

    func setTranslateState(enabled: Bool, installed: Bool) {
        if !installed {
            setButtonTitle(translateBtn, title: "번역 미설치", accent: NSColor.systemGray.withAlphaComponent(0.35))
        } else if enabled {
            setButtonTitle(translateBtn, title: "번역 ON", accent: NSColor.systemBlue.withAlphaComponent(0.75))
        } else {
            setButtonTitle(translateBtn, title: "번역 OFF", accent: nil)
        }
    }

    func setDisplayMode(_ mode: SubtitleDisplayMode) {
        setButtonTitle(modeBtn, title: mode.shortLabel)
    }

    func setSpeaking(_ speaking: Bool) {
        if isPausedState { return }
        statusDot.layer?.backgroundColor = speaking
            ? NSColor.systemGreen.cgColor
            : NSColor(calibratedWhite: 0.75, alpha: 0.6).cgColor
    }

    /// Shows one held line, or removes it when `line` is nil.
    func setPinned(_ line: SubtitleEntry?) {
        pinnedView.isHidden = line == nil
        if let line {
            pinnedView.set(original: line.original, translation: line.translation, fontSize: currentFontSize)
        }
        fitPinned()
    }

    private func fitPinned() {
        let height = pinnedView.isHidden ? 0 : pinnedView.height(for: bounds.width - 24)
        let extra = height > 0 ? height + 6 : 0
        guard abs(extra - pinnedExtra) > 0.5 else { return }
        let delta = extra - pinnedExtra
        pinnedExtra = extra
        pinnedHeight?.constant = height
        onPinnedResize?(delta)
    }

    func updateBanner(primary: String, secondary: String) {
        updateRows([RenderedRow(id: -1, primary: primary, secondary: secondary, isPartial: false)])
    }

    /// Incrementally updates existing TurnRowViews in place (O(1) for live streaming tokens)
    /// and preserves scroll position when the user is reading older turns.
    func updateRows(_ rows: [RenderedRow]) {
        let wasPinned = !userScrolledUp
        renderedRows = rows

        let newIds = rows.map(\.id)
        if newIds != orderedIds {
            // Remove rows no longer in history
            let newIdSet = Set(newIds)
            for (id, view) in rowViewsById where !newIdSet.contains(id) {
                turnsStack.removeArrangedSubview(view)
                view.removeFromSuperview()
                rowViewsById.removeValue(forKey: id)
            }
            // Append newly added rows in order
            for id in newIds where rowViewsById[id] == nil {
                let rowView = TurnRowView(entryId: id)
                if id >= 0 {  // Status banners are not subtitles
                    rowView.onClick = { [weak self] in self?.onPickLine?($0) }
                    rowView.toolTip = "눌러서 이 줄 붙잡아두기"
                }
                rowViewsById[id] = rowView
                turnsStack.addArrangedSubview(rowView)
                NSLayoutConstraint.activate([
                    rowView.widthAnchor.constraint(equalTo: turnsStack.widthAnchor),
                ])
            }
            orderedIds = newIds
        }

        refreshRowStylesAndContent()

        if wasPinned {
            scrollToBottom()
        } else {
            jumpLatestBtn.isHidden = false
        }
    }

    private func refreshRowStylesAndContent() {
        let maxWidth = max(240, bounds.width - 40)
        let total = renderedRows.count
        for (idx, row) in renderedRows.enumerated() {
            guard let rowView = rowViewsById[row.id] else { continue }
            let ageIndex = total - 1 - idx
            rowView.update(
                primary: row.primary,
                secondary: row.secondary,
                fontSize: currentFontSize,
                ageIndex: ageIndex,
                isPartial: row.isPartial,
                showSeparator: idx > 0,
                maxWidth: maxWidth
            )
        }
    }

    @objc private func handlePause() { onTogglePause?() }
    @objc private func handleLanguage() {
        let code = (langPopup.titleOfSelectedItem ?? "JA").lowercased()
        onSelectLanguage?(code)
    }
    @objc private func handleTargetLanguage() {
        let code = (targetLangPopup.titleOfSelectedItem ?? "KO").lowercased()
        onSelectTargetLanguage?(code)
    }
    @objc private func handleTranslate() { onToggleTranslate?() }
    @objc private func handleMode() { onCycleMode?() }
    @objc private func handleSettings() { onToggleSettings?(settingsBtn) }
    @objc private func handleLock() { onLockClickThrough?() }
    @objc private func handleQuit() { onQuit?() }
}
