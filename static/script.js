// ===================================
// Hate Speech Detection - JavaScript
// Dynamic Functionality & Theme Management
// ===================================

// === Configuration ===
const API_ENDPOINT = '/predict';
const THEME_STORAGE_KEY = 'hatespeech-theme';
const MAX_CHARS = 5000;

// === DOM Elements ===
const elements = {
    form: document.getElementById('analysisForm'),
    textInput: document.getElementById('textInput'),
    charCounter: document.getElementById('charCounter'),
    clearBtn: document.getElementById('clearBtn'),
    analyzeBtn: document.getElementById('analyzeBtn'),
    resultsSection: document.getElementById('resultsSection'),
    resultsContent: document.getElementById('resultsContent'),
    loadingState: document.getElementById('loadingState'),
    themeSwitcher: document.getElementById('themeSwitcher'),
    themeButtons: document.querySelectorAll('.theme-btn'),
    feedbackSection: document.getElementById('feedbackSection'),
    feedbackForm: document.getElementById('feedbackForm'),
    feedbackSuccess: document.getElementById('feedbackSuccess'),
    correctionSection: document.getElementById('correctionSection'),
    feedbackReason: document.getElementById('feedbackReason')
};

// === Theme Management (light / dark only) ===
class ThemeManager {
    constructor() {
        this.currentTheme = this.loadTheme();
        this.init();
    }

    init() {
        this.applyTheme(this.currentTheme);
        this.attachEventListeners();
    }

    loadTheme() {
        const saved = localStorage.getItem(THEME_STORAGE_KEY);
        if (saved === 'light' || saved === 'dark') return saved;
        return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }

    saveTheme(theme) {
        localStorage.setItem(THEME_STORAGE_KEY, theme);
    }

    applyTheme(theme) {
        document.documentElement.setAttribute('data-theme', theme);
        this.currentTheme = theme;
        this.updateActiveButton(theme);
        this.saveTheme(theme);
    }

    updateActiveButton(theme) {
        elements.themeButtons.forEach(btn => {
            btn.classList.toggle('active', btn.dataset.theme === theme);
        });
    }

    attachEventListeners() {
        elements.themeButtons.forEach(btn => {
            btn.addEventListener('click', () => {
                this.applyTheme(btn.dataset.theme);
                btn.style.transform = 'scale(1.2) rotate(15deg)';
                setTimeout(() => { btn.style.transform = ''; }, 200);
            });
        });
    }
}

// === Character Counter ===
class CharacterCounter {
    constructor(input, counter) {
        this.input = input;
        this.counter = counter;
        this.init();
    }

    init() {
        this.update();
        this.input.addEventListener('input', () => this.update());
    }

    update() {
        const count = this.input.value.length;
        this.counter.textContent = `${count} / ${MAX_CHARS}`;

        // Color coding based on usage
        if (count > MAX_CHARS * 0.9) {
            this.counter.style.color = 'var(--error-color)';
        } else if (count > MAX_CHARS * 0.7) {
            this.counter.style.color = 'var(--warning-color)';
        } else {
            this.counter.style.color = 'var(--text-tertiary)';
        }
    }
}

// === API Handler ===
class APIHandler {
    async predict(text) {
        try {
            const response = await fetch(API_ENDPOINT, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text })
            });

            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.detail || 'Prediction failed');
            }

            return await response.json();
        } catch (error) {
            console.error('API Error:', error);
            throw error;
        }
    }
}

// === Results Renderer ===
class ResultsRenderer {
    constructor(container) {
        this.container = container;
    }

    render(data) {
        const { prediction, confidence, description, color, all_probabilities } = data;

        this.container.innerHTML = `
            <div class="result-card" style="border-left-color: ${color}">
                <div class="result-label">Classification</div>
                <div class="result-value" style="color: ${color}">
                    ${this.getIcon(prediction)} ${prediction}
                </div>
                <div class="result-description">${description}</div>
            </div>

            <div class="result-card">
                <div class="result-label">Confidence Score</div>
                <div class="result-value">${(confidence * 100).toFixed(1)}%</div>
                <div class="result-description">
                    The model is ${this.getConfidenceLevel(confidence)} about this classification.
                </div>
            </div>

            <div class="result-card">
                <div class="result-label">Detailed Probabilities</div>
                <div class="confidence-bars">
                    ${this.renderProbabilityBars(all_probabilities)}
                </div>
            </div>
        `;

        // Animate the bars
        setTimeout(() => {
            document.querySelectorAll('.confidence-bar-fill').forEach(bar => {
                bar.style.width = bar.dataset.width;
            });
        }, 100);
    }

    renderProbabilityBars(probabilities) {
        const colors = {
            'Hate Speech': '#ef4444',
            'Offensive Language': '#f59e0b',
            'Neither': '#10b981'
        };

        return Object.entries(probabilities)
            .map(([label, prob]) => {
                const percentage = (prob * 100).toFixed(1);
                return `
                    <div class="confidence-item">
                        <div class="confidence-label">
                            <span>${label}</span>
                            <span style="font-family: var(--font-mono)">${percentage}%</span>
                        </div>
                        <div class="confidence-bar-bg">
                            <div 
                                class="confidence-bar-fill" 
                                data-width="${percentage}%"
                                style="width: 0%; background: ${colors[label]}"
                            ></div>
                        </div>
                    </div>
                `;
            })
            .join('');
    }

    getIcon(prediction) {
        const icons = {
            'Hate Speech': '🚫',
            'Offensive Language': '⚠️',
            'Neither': '✅'
        };
        return icons[prediction] || '📊';
    }

    getConfidenceLevel(confidence) {
        if (confidence >= 0.9) return 'very confident';
        if (confidence >= 0.7) return 'confident';
        if (confidence >= 0.5) return 'moderately confident';
        return 'uncertain';
    }

    showError(message) {
        this.container.innerHTML = `
            <div class="result-card" style="border-left-color: var(--error-color)">
                <div class="result-label">Error</div>
                <div class="result-value" style="color: var(--error-color)">
                    ❌ Analysis Failed
                </div>
                <div class="result-description">
                    ${message || 'An unexpected error occurred. Please try again.'}
                </div>
            </div>
        `;
    }
}

// === Form Handler ===
class FormHandler {
    constructor(feedbackHandler) {
        this.apiHandler = new APIHandler();
        this.resultsRenderer = new ResultsRenderer(elements.resultsContent);
        this.feedbackHandler = feedbackHandler;
        this.currentResult = null;
        this.init();
    }

    init() {
        elements.form.addEventListener('submit', (e) => this.handleSubmit(e));
        elements.clearBtn.addEventListener('click', () => this.clearForm());

        // Auto-resize textarea
        elements.textInput.addEventListener('input', () => {
            elements.textInput.style.height = 'auto';
            elements.textInput.style.height = elements.textInput.scrollHeight + 'px';
        });
    }

    async handleSubmit(e) {
        e.preventDefault();

        const text = elements.textInput.value.trim();

        if (!text) {
            this.showMessage('Please enter some text to analyze.', 'warning');
            return;
        }

        if (text.length > MAX_CHARS) {
            this.showMessage(`Text exceeds maximum length of ${MAX_CHARS} characters.`, 'error');
            return;
        }

        this.showLoading();

        try {
            const result = await this.apiHandler.predict(text);
            this.currentResult = result;
            this.showResults(result);
        } catch (error) {
            this.showError(error.message);
        }
    }

    showLoading() {
        elements.analyzeBtn.disabled = true;
        elements.analyzeBtn.innerHTML = `
            <span class="btn-text">Analyzing...</span>
            <span class="btn-icon">⏳</span>
        `;
        elements.resultsSection.classList.add('hidden');
        elements.feedbackSection.classList.add('hidden');
        elements.loadingState.classList.remove('hidden');

        // Scroll to loading state
        elements.loadingState.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    showResults(data) {
        elements.analyzeBtn.disabled = false;
        elements.analyzeBtn.innerHTML = `
            <span class="btn-text">Analyze Text</span>
            <span class="btn-icon">🔍</span>
        `;
        elements.loadingState.classList.add('hidden');
        elements.resultsSection.classList.remove('hidden');

        this.resultsRenderer.render(data);

        // Scroll to results
        setTimeout(() => {
            elements.resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

            // Show feedback section after results
            if (this.feedbackHandler) {
                this.feedbackHandler.showFeedbackSection(data);
            }
        }, 100);
    }

    showError(message) {
        elements.analyzeBtn.disabled = false;
        elements.analyzeBtn.innerHTML = `
            <span class="btn-text">Analyze Text</span>
            <span class="btn-icon">🔍</span>
        `;
        elements.loadingState.classList.add('hidden');
        elements.resultsSection.classList.remove('hidden');

        this.resultsRenderer.showError(message);

        // Scroll to error
        setTimeout(() => {
            elements.resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 100);
    }

    showMessage(message, type = 'info') {
        // Simple alert for now - could be enhanced with custom toast notifications
        alert(message);
    }

    clearForm() {
        elements.textInput.value = '';
        elements.textInput.style.height = 'auto';
        elements.resultsSection.classList.add('hidden');
        elements.textInput.focus();

        // Add a subtle animation
        elements.textInput.style.transform = 'scale(0.98)';
        setTimeout(() => {
            elements.textInput.style.transform = 'scale(1)';
        }, 100);
    }
}

// === Scroll Animations ===
class ScrollAnimations {
    constructor() {
        this.init();
    }

    init() {
        const observerOptions = {
            threshold: 0.1,
            rootMargin: '0px 0px -50px 0px'
        };

        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.style.opacity = '1';
                    entry.target.style.transform = 'translateY(0)';
                }
            });
        }, observerOptions);

        // Observe elements with animation classes
        document.querySelectorAll('.glass-card, .info-card').forEach(el => {
            el.style.opacity = '0';
            el.style.transform = 'translateY(20px)';
            el.style.transition = 'opacity 0.6s ease, transform 0.6s ease';
            observer.observe(el);
        });
    }
}

// === Feedback Handler ===
class FeedbackHandler {
    constructor() {
        this.currentPrediction = null;
        this.init();
    }

    init() {
        // Feedback yes/no buttons
        const feedbackButtons = document.querySelectorAll('.feedback-btn');
        feedbackButtons.forEach(btn => {
            btn.addEventListener('click', (e) => this.handleFeedbackChoice(e));
        });

        // Feedback form submission
        elements.feedbackForm.addEventListener('submit', (e) => this.handleFeedbackSubmit(e));
    }

    showFeedbackSection(predictionData) {
        this.currentPrediction = predictionData;
        elements.feedbackSection.classList.remove('hidden');
        elements.feedbackForm.classList.remove('hidden');
        elements.feedbackSuccess.classList.add('hidden');
        elements.correctionSection.classList.add('hidden');

        // Reset form
        elements.feedbackForm.reset();
        document.querySelectorAll('.feedback-btn').forEach(btn => {
            btn.classList.remove('active');
        });

        // Scroll to feedback section
        setTimeout(() => {
            elements.feedbackSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 300);
    }

    handleFeedbackChoice(e) {
        const button = e.currentTarget;
        const isCorrect = button.dataset.correct === 'true';

        // Update button states
        document.querySelectorAll('.feedback-btn').forEach(btn => {
            btn.classList.remove('active');
        });
        button.classList.add('active');

        // Show/hide correction section
        if (isCorrect) {
            elements.correctionSection.classList.add('hidden');
        } else {
            elements.correctionSection.classList.remove('hidden');
        }
    }

    async handleFeedbackSubmit(e) {
        e.preventDefault();

        const feedbackBtn = document.querySelector('.feedback-btn.active');
        if (!feedbackBtn) {
            alert('Please select whether the classification is correct or not.');
            return;
        }

        const isCorrect = feedbackBtn.dataset.correct === 'true';
        let userCorrection = this.currentPrediction.prediction;

        // If user said it's wrong, get their correction
        if (!isCorrect) {
            const selectedRadio = document.querySelector('input[name="correction"]:checked');
            if (!selectedRadio) {
                alert('Please select the correct classification.');
                return;
            }
            userCorrection = selectedRadio.value;
        }

        const feedbackReason = elements.feedbackReason.value.trim();

        // Prepare feedback data
        const feedbackData = {
            text: elements.textInput.value.trim(),
            model_prediction: this.currentPrediction.prediction,
            model_confidence: this.currentPrediction.confidence,
            user_correction: userCorrection,
            is_correct: isCorrect,
            feedback_reason: feedbackReason || 'No reason provided',
            all_probabilities: this.currentPrediction.all_probabilities
        };

        try {
            const response = await fetch('/feedback', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(feedbackData)
            });

            if (!response.ok) {
                throw new Error('Failed to submit feedback');
            }

            const result = await response.json();

            // Show success message
            elements.feedbackForm.classList.add('hidden');
            elements.feedbackSuccess.classList.remove('hidden');

            // Scroll to success message
            setTimeout(() => {
                elements.feedbackSuccess.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }, 100);

        } catch (error) {
            console.error('Feedback submission error:', error);
            alert('Failed to submit feedback. Please try again.');
        }
    }
}

// === Keyboard Shortcuts ===
class KeyboardShortcuts {
    constructor() {
        this.init();
    }

    init() {
        document.addEventListener('keydown', (e) => {
            // Ctrl/Cmd + Enter to submit
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                e.preventDefault();
                elements.form.dispatchEvent(new Event('submit'));
            }

            // Escape to clear
            if (e.key === 'Escape') {
                elements.clearBtn.click();
            }
        });
    }
}

// === Initialize Application ===
document.addEventListener('DOMContentLoaded', () => {
    console.log('🚀 Hate Speech Detection App Initialized');

    // Initialize all components
    new ThemeManager();
    new CharacterCounter(elements.textInput, elements.charCounter);

    // Initialize feedback handler first
    const feedbackHandler = new FeedbackHandler();

    // Pass feedback handler to form handler
    new FormHandler(feedbackHandler);

    new ScrollAnimations();
    new KeyboardShortcuts();

    // Add a welcome animation
    document.body.style.opacity = '0';
    setTimeout(() => {
        document.body.style.transition = 'opacity 0.5s ease';
        document.body.style.opacity = '1';
    }, 100);

    // Focus on text input
    elements.textInput.focus();

    console.log('✨ Ready to analyze text!');
    console.log('💡 Tip: Press Ctrl+Enter to submit, Escape to clear');
});

// === Service Worker (Optional - for PWA) ===
if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
        // Uncomment to enable service worker
        // navigator.serviceWorker.register('/sw.js')
        //     .then(reg => console.log('Service Worker registered'))
        //     .catch(err => console.log('Service Worker registration failed'));
    });
}
