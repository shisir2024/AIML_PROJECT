document.addEventListener('DOMContentLoaded', function() {
    const dropArea = document.getElementById('drop-area');
    const fileInput = document.getElementById('file-input');
    const fileName = document.getElementById('file-name');
    const uploadForm = document.getElementById('upload-form');
    const loading = document.getElementById('loading');
    
    // Check if elements exist before adding event listeners
    if (dropArea && fileInput) {
        // Handle drag and drop events
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropArea.addEventListener(eventName, preventDefaults, false);
        });
        
        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }
        
        ['dragenter', 'dragover'].forEach(eventName => {
            dropArea.addEventListener(eventName, highlight, false);
        });
        
        ['dragleave', 'drop'].forEach(eventName => {
            dropArea.addEventListener(eventName, unhighlight, false);
        });
        
        function highlight() {
            dropArea.style.borderColor = '#3498db';
            dropArea.style.backgroundColor = 'rgba(52, 152, 219, 0.1)';
        }
        
        function unhighlight() {
            dropArea.style.borderColor = '#3498db';
            dropArea.style.backgroundColor = '';
        }
        
        // Handle dropped files
        dropArea.addEventListener('drop', handleDrop, false);
        
        function handleDrop(e) {
            const dt = e.dataTransfer;
            const files = dt.files;
            handleFiles(files);
        }
        
        // Handle file input change
        dropArea.addEventListener('click', () => {
            fileInput.click();
        });
        
        fileInput.addEventListener('change', function() {
            handleFiles(this.files);
        });
        
        function handleFiles(files) {
            if (files.length > 0) {
                const file = files[0];
                if (file.type.match('image.*')) {
                    fileName.textContent = `Selected file: ${file.name}`;
                    fileName.style.display = 'block';
                } else {
                    alert('Please select an image file (JPG, PNG, JPEG).');
                    fileName.style.display = 'none';
                }
            }
        }
    }
    
    // Show loading when form is submitted
    if (uploadForm && loading) {
        uploadForm.addEventListener('submit', function() {
            loading.style.display = 'block';
            const resultCard = document.getElementById('result-card');
            if (resultCard) {
                resultCard.style.display = 'none';
            }
        });
    }
    
    // If there's a result, show the result card with animation
    const resultCard = document.getElementById('result-card');
    if (resultCard) {
        setTimeout(() => {
            resultCard.classList.add('show');
        }, 300);
    }
    
    // Smooth scrolling for anchor links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
});