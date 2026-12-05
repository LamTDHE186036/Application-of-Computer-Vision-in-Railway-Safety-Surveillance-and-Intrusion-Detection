async function loadCamerasList() {
    const camSelect = document.getElementById('live_cam_select');
    if (!camSelect) return;

    try {
        const res = await fetch('/get_cameras?t=' + new Date().getTime());
        if (!res.ok) throw new Error("Mã phản hồi: " + res.status);
        const data = await res.json();

        camSelect.innerHTML = '';

        const optAuto = document.createElement('option');
        optAuto.value = 'auto';
        optAuto.text = 'Tự động chọn (Camera đầu tiên phát hiện được)';
        camSelect.appendChild(optAuto);

        if (data && data.cameras && Array.isArray(data.cameras) && data.cameras.length > 0) {
            data.cameras.forEach(cam => {
                const opt = document.createElement('option');
                opt.value = String(cam.index);
                opt.text = `Camera [Cổng ${cam.index}]: ${cam.name}`;
                camSelect.appendChild(opt);
            });
        }

        const currentVal = String(currentObsCam || (data ? data.configured : 'auto') || 'auto');
        const hasOption = Array.from(camSelect.options).some(opt => opt.value === currentVal);
        camSelect.value = hasOption ? currentVal : 'auto';
    } catch (e) {
        console.warn("Lỗi tải danh sách camera:", e);
    }
}

async function onLiveCameraChange(camVal) {
    const selectedCam = String(camVal || 'auto').trim();
    try {
        const res = await fetch('/set_settings', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ obs_cam: selectedCam })
        });
        if (res.ok) {
            currentObsCam = selectedCam;
            if (currentMode === 'live') {
                const mainImg = document.getElementById('main_preview');
                if (!mainImg || !mainImg.src || mainImg.src.indexOf('/video_feed/obs') === -1) {
                    startStream('obs', isMonitoring ? 1 : 0);
                }
            }
        } else {
            alert("Không thể chuyển nguồn camera, vui lòng thử lại!");
        }
    } catch (err) {
        console.error("Lỗi chuyển nguồn camera:", err);
        alert("Lỗi kết nối khi chuyển nguồn camera!");
    }
}

// ===== MODAL CÀI ĐẶT THAM SỐ AI =====
function openSettingsModal() {
    const modal = document.getElementById('settings_modal');
    if (!modal) return;

    // Đồng bộ giá trị Confidence
    const confSlider = document.getElementById('modal_conf_slider');
    const confInput = document.getElementById('modal_conf_input');
    if (confSlider) confSlider.value = currentConfValue;
    if (confInput) confInput.value = currentConfValue;

    // Đồng bộ giá trị Dwell Time (thời gian dừng đỗ cho phép)
    const dwellSlider = document.getElementById('modal_dwell_slider');
    const dwellInput = document.getElementById('modal_dwell_input');
    if (dwellSlider) dwellSlider.value = currentDwellValue;
    if (dwellInput) dwellInput.value = currentDwellValue;

    modal.classList.add('active');
}

function closeSettingsModal() {
    const modal = document.getElementById('settings_modal');
    if (modal) modal.classList.remove('active');
}

function syncModalConf(val) {
    let num = parseFloat(val);
    if (isNaN(num)) return;
    if (num < 0.1) num = 0.1;
    if (num > 1.0) num = 1.0;
    document.getElementById('modal_conf_slider').value = num;
    document.getElementById('modal_conf_input').value = num;
}

function syncModalDwell(val) {
    let num = parseFloat(val);
    if (isNaN(num)) return;
    if (num < 1) num = 1;
    if (num > 60) num = 60;
    const dwellSlider = document.getElementById('modal_dwell_slider');
    const dwellInput = document.getElementById('modal_dwell_input');
    if (dwellSlider) dwellSlider.value = num;
    if (dwellInput) dwellInput.value = num;
}

async function saveSettingsFromModal() {
    const confVal = parseFloat(document.getElementById('modal_conf_input').value) || 0.5;
    const dwellVal = parseFloat(document.getElementById('modal_dwell_input').value) || 5.0;

    try {
        const payload = {
            conf: confVal,
            dwell_time: dwellVal
        };

        const res = await fetch('/set_settings', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (res.ok) {
            currentConfValue = confVal;
            currentDwellValue = dwellVal;

            updateAlarmUI(false);
            closeSettingsModal();
            alert("Đã lưu cấu hình AI thành công!");
        } else {
            alert("Không thể lưu cấu hình, vui lòng thử lại!");
        }
    } catch (err) {
        console.error("Lỗi lưu cấu hình:", err);
        alert("Lỗi kết nối khi lưu cấu hình!");
    }
}
