
// Update sentence from the server
function updateSentence() {
    fetch('/get_sentence')
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.json();
        })
        .then(data => {
            document.getElementById('sentence-display').innerText = data.sentence || "Your translated text will appear here...";
        })
        .catch(error => {
            console.error('Error fetching sentence:', error);
        });
}

// Reset the current sentence
function resetSentence() {
    const button = document.getElementById('clear-button');
    const originalText = button.innerHTML;
    
    button.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Clearing...';
    button.disabled = true;
    
    fetch('/api/reset_sentence')
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.json();
        })
        .then(data => {
            updateSentence();
            setTimeout(() => {
                button.innerHTML = originalText;
                button.disabled = false;
            }, 500);
        })
        .catch(error => {
            console.error('Error resetting sentence:', error);
            button.innerHTML = originalText;
            button.disabled = false;
        });
}

// Speak the current sentence
function speakSentence() {
    const button = document.getElementById('speak-button');
    const originalText = button.innerHTML;
    
    button.innerHTML = '<i class="fas fa-volume-up"></i> Speaking...';
    button.disabled = true;
    
    fetch('/speak_sentence')
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.json();
        })
        .then(data => {
            if (data.result === 'success') {
                console.log('Speaking: ' + data.sentence);
                setTimeout(() => {
                    button.innerHTML = originalText;
                    button.disabled = false;
                }, 2000);
            } else {
                console.error('Error speaking sentence:', data.message);
                button.innerHTML = originalText;
                button.disabled = false;
                
                // Show error toast
                showToast(data.message || 'Error speaking sentence', 'error');
            }
        })
        .catch(error => {
            console.error('Error speaking sentence:', error);
            button.innerHTML = originalText;
            button.disabled = false;
        });
}

// Toggle dark mode
function toggleDarkMode() {
    document.body.classList.toggle('dark-mode');
    const button = document.getElementById('theme-toggle');
    
    if (document.body.classList.contains('dark-mode')) {
        button.innerHTML = '<i class="fas fa-sun"></i> Light Mode';
        localStorage.setItem('darkMode', 'enabled');
    } else {
        button.innerHTML = '<i class="fas fa-moon"></i> Dark Mode';
        localStorage.setItem('darkMode', 'disabled');
    }
}

// Show toast notification
function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.innerHTML = message;
    
    document.body.appendChild(toast);
    
    setTimeout(() => {
        toast.classList.add('show');
    }, 10);
    
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => {
            document.body.removeChild(toast);
        }, 300);
    }, 3000);
}

// Update system status indicators
function updateSystemStatus() {
    fetch('/system_status')
        .then(response => response.json())
        .then(data => {
            const statusContainer = document.getElementById('system-status');
            if (!statusContainer) return;
            
            statusContainer.innerHTML = '';
            
            for (const [module, status] of Object.entries(data.modules)) {
                const statusClass = status ? 'status-badge-success' : 'status-badge-danger';
                const statusText = status ? 'Available' : 'Unavailable';
                
                const badge = document.createElement('div');
                badge.className = 'system-status-item';
                badge.innerHTML = `
                    ${module} <span class="status-badge ${statusClass}">${statusText}</span>
                `;
                
                statusContainer.appendChild(badge);
            }
        })
        .catch(error => {
            console.error('Error updating system status:', error);
        });
}

// Initialize when the page loads
document.addEventListener('DOMContentLoaded', () => {
    // Set up interval to update sentence
    setInterval(updateSentence, 1000);
    
    // Check for saved theme preference
    if (localStorage.getItem('darkMode') === 'enabled') {
        document.body.classList.add('dark-mode');
        const themeToggle = document.getElementById('theme-toggle');
        if (themeToggle) {
            themeToggle.innerHTML = '<i class="fas fa-sun"></i> Light Mode';
        }
    }
    
    // Hide loading animation when video loads
    const videoImg = document.getElementById('video-feed');
    if (videoImg) {
        videoImg.onload = function() {
            const loadingElement = document.getElementById('loading');
            if (loadingElement) {
                loadingElement.style.display = 'none';
            }
        };
    }
    
    // Update system status if needed
    if (document.getElementById('system-status')) {
        updateSystemStatus();
        setInterval(updateSystemStatus, 30000); // Update every 30 seconds
    }
});
        