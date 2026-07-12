'use strict';

/* VibKit dashboard interactions: drop zone, form validation, optional chart. */
document.addEventListener('DOMContentLoaded', function () {
    var dropZone = document.getElementById('drop-zone');
    var fileInput = document.getElementById('file-input');
    var fileName = document.getElementById('file-name');
    var dropText = document.getElementById('drop-text');
    var uploadForm = document.getElementById('upload-form');

    /* ---- Drop zone interaction ---- */
    if (dropZone && fileInput) {
        // Click the drop zone to trigger the hidden file input.
        dropZone.addEventListener('click', function () {
            fileInput.click();
        });

        // Keyboard accessibility: Enter / Space opens the file picker.
        dropZone.addEventListener('keydown', function (e) {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                fileInput.click();
            }
        });

        // Drag events toggle the highlight class.
        dropZone.addEventListener('dragover', function (e) {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });

        dropZone.addEventListener('dragleave', function () {
            dropZone.classList.remove('dragover');
        });

        dropZone.addEventListener('drop', function (e) {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                fileInput.files = e.dataTransfer.files;
                updateFileName(fileInput.files[0]);
            }
        });

        // Update the label when a file is selected via the picker.
        fileInput.addEventListener('change', function () {
            if (fileInput.files && fileInput.files.length > 0) {
                updateFileName(fileInput.files[0]);
            }
        });
    }

    function updateFileName(file) {
        if (fileName) {
            fileName.textContent = '已选择：' + file.name + ' (' + formatSize(file.size) + ')';
        }
        if (dropText) {
            dropText.textContent = '点击重新选择文件';
        }
    }

    function formatSize(bytes) {
        if (bytes < 1024) {
            return bytes + ' B';
        }
        if (bytes < 1024 * 1024) {
            return (bytes / 1024).toFixed(1) + ' KB';
        }
        return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
    }

    /* ---- Form validation ---- */
    var MAX_SIZE = 10 * 1024 * 1024; // 10 MB

    if (uploadForm) {
        uploadForm.addEventListener('submit', function (e) {
            // Check that a file is selected.
            if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
                e.preventDefault();
                showAlert('请先选择一个振动信号文件。');
                return;
            }

            var file = fileInput.files[0];

            // Check file size.
            if (file.size > MAX_SIZE) {
                e.preventDefault();
                showAlert('文件过大（' + formatSize(file.size) + '），最大支持 10MB。');
                return;
            }

            // Check file extension.
            var lowerName = file.name.toLowerCase();
            if (!lowerName.endsWith('.csv') && !lowerName.endsWith('.mat')) {
                e.preventDefault();
                showAlert('仅支持 CSV 与 MAT 格式的文件。');
                return;
            }
        });
    }

    // Display an inline alert at the top of the form (replaces any previous one).
    function showAlert(message) {
        var existing = document.getElementById('js-alert');
        if (existing) {
            existing.remove();
        }
        var alertDiv = document.createElement('div');
        alertDiv.id = 'js-alert';
        alertDiv.className = 'alert alert-warning';
        alertDiv.setAttribute('role', 'alert');
        alertDiv.textContent = message;
        if (uploadForm) {
            uploadForm.parentNode.insertBefore(alertDiv, uploadForm);
        }
    }

    /* ---- Optional: feature importance chart on results page ---- */
    var chartCanvas = document.getElementById('feature-chart');
    if (chartCanvas && typeof Chart !== 'undefined') {
        var data = null;
        try {
            // Read from a data attribute (JSON) if provided.
            var raw = chartCanvas.getAttribute('data-feature-importance');
            if (raw) {
                data = JSON.parse(raw);
            } else if (window.VIBKIT_RESULT && window.VIBKIT_RESULT.featureImportance) {
                data = window.VIBKIT_RESULT.featureImportance;
            }
        } catch (err) {
            data = null;
        }

        if (data) {
            var labels = Object.keys(data);
            var values = labels.map(function (k) { return data[k]; });

            // Keep at most the top 5 features (assume already sorted server-side).
            if (labels.length > 5) {
                labels = labels.slice(0, 5);
                values = values.slice(0, 5);
            }

            // Display highest-importance feature at the top of the horizontal bar chart.
            labels.reverse();
            values.reverse();

            // eslint-disable-next-line no-new
            new Chart(chartCanvas.getContext('2d'), {
                type: 'bar',
                data: {
                    labels: labels,
                    datasets: [{
                        label: '特征重要性',
                        data: values,
                        backgroundColor: 'rgba(13, 110, 253, 0.7)',
                        borderColor: 'rgba(13, 110, 253, 1)',
                        borderWidth: 1
                    }]
                },
                options: {
                    indexAxis: 'y',
                    responsive: true,
                    plugins: {
                        legend: { display: false },
                        title: { display: true, text: '特征重要性 Top 5' }
                    },
                    scales: {
                        x: { beginAtZero: true }
                    }
                }
            });
        }
    }
});
