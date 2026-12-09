// ===== QUẢN LÝ GIÁM SÁT & CAMERA / VIDEO =====

// ===== HỆ THỐNG ÂM THANH CẢNH BÁO TỰ ĐỘNG =====
const alertAudios = {
    'train_approaching': new Audio('/audio_alerts/tausaptoi.mp3'),
    'no_train': new Audio('/audio_alerts/khongcotau.mp3')
};

let currentlyPlayingMode = null;

// Lắng nghe khi hết câu: nếu không còn vi phạm thì giải phóng cờ trạng thái
Object.values(alertAudios).forEach(a => {
    a.addEventListener('ended', () => {
        if (!a.loop) {
            currentlyPlayingMode = null;
        }
    });
});

function playAlarmAudio(mode) {
    const audio = alertAudios[mode];
    if (!audio) return;

    // Nếu đang phát dở bài của chế độ khác, dừng ngay lập tức để phát chế độ mới
    if (currentlyPlayingMode && currentlyPlayingMode !== mode) {
        forceStopAlarmAudio();
    }

    // Đang có vi phạm -> bật chế độ lặp lại (loop = true)
    audio.loop = true;

    if (audio.paused) {
        currentlyPlayingMode = mode;
        audio.play().catch(e => {
            console.warn("Trình duyệt đang chờ người dùng tương tác để phát âm thanh:", e);
        });
    }
}

// Khi hết xâm nhập: tắt chế độ lặp (loop = false), để âm thanh đọc nốt câu hiện tại rồi tự dừng
function stopAlarmAudioGracefully() {
    Object.values(alertAudios).forEach(a => {
        a.loop = false;
    });
}

// Khi người dùng bấm Dừng giám sát hoặc chuyển chế độ: ngắt cưỡng bức ngay lập tức
function forceStopAlarmAudio() {
    Object.values(alertAudios).forEach(a => {
        a.loop = false;
        if (!a.paused) {
            a.pause();
        }
        a.currentTime = 0;
    });
    currentlyPlayingMode = null;
}

// Mở khóa âm thanh ngay khi người dùng click bất kỳ vị trí nào trên trang
document.addEventListener('click', () => {
    Object.values(alertAudios).forEach(a => {
        a.load();
    });
}, { once: true });

function setTrainMode(mode) {
    currentTrainMode = mode;
    forceStopAlarmAudio();
    updateAlarmUI(false);

    fetch('/set_train_mode', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ train_mode: mode })
    }).catch(e => console.warn("Lỗi set_train_mode:", e));
}

function updateAlarmUI(isAlarm) {
    const header = document.getElementById('alarm_header');
    const txt = document.getElementById('alarm_text');
    const btnTrain = document.getElementById('btn_mode_train');
    const btnNoTrain = document.getElementById('btn_mode_notrain');

    if (btnTrain && btnNoTrain) {
        if (currentTrainMode === 'train_approaching') {
            btnTrain.className = 'btn-mode-train active';
            btnNoTrain.className = 'btn-mode-train';
        } else {
            btnTrain.className = 'btn-mode-train';
            btnNoTrain.className = 'btn-mode-train active';
        }
    }

    if (!header || !txt) return;

    header.classList.remove('alarm-safe', 'alarm-danger');

    if (!isAlarm) {
        header.classList.add('alarm-safe');
        txt.innerText = "An toàn!";
        stopAlarmAudioGracefully();
    } else if (currentTrainMode === 'train_approaching') {
        header.classList.add('alarm-danger');
        txt.innerText = "Phát hiện vật thể xâm nhập vùng nguy hiểm!";
        if (isMonitoring) {
            playAlarmAudio('train_approaching');
        }
    } else {
        header.classList.add('alarm-danger');
        txt.innerText = "Vật thể quá lâu trong vùng nguy hiểm!";
        if (isMonitoring) {
            playAlarmAudio('no_train');
        }
    }
}

// Bắt đầu / dừng giám sát  
function toggleMonitor() {
    if (!isMonitoring) {
        startMonitor();
    } else {
        stopMonitor();
    }
}

function hasUploadedVideoFile() {
    const input = document.getElementById('input_video');
    return Boolean(input && input.files && input.files[0]);
}

function resetUploadedVideoUI() {
    const input = document.getElementById('input_video');
    if (input) input.value = "";

    const thumb = document.getElementById('thumb_video');
    if (thumb) {
        thumb.src = "";
        thumb.style.display = 'none';
    }

    const zone = document.getElementById('zone_video');
    if (zone) zone.classList.remove('has-file');

    const statusText = document.getElementById('vid_status_text');
    if (statusText) statusText.innerText = "Kéo thả hoặc tải video lên";
}

function setMode(mode) {
    if (typeof cancelROIDraw === 'function') cancelROIDraw();
    if (isMonitoring) stopMonitor();
    currentMode = mode;

    document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
    const btnMap = { 'video': 'btn_vid', 'live': 'btn_live' };
    const activeBtn = document.getElementById(btnMap[mode] || 'btn_vid');
    if (activeBtn) activeBtn.classList.add('active');

    const secVideo = document.getElementById('sec_video');
    const secLive = document.getElementById('sec_live');
    if (secVideo) secVideo.classList.toggle('active', mode === 'video');
    if (secLive) secLive.classList.toggle('active', mode === 'live');

    const mediaTitle = document.getElementById('media_title_text');
    const statusBadge = document.getElementById('media_status_badge');

    if (mode === 'live') {
        // Chuyển sang Live View: xóa sạch toàn bộ trạng thái & tệp ở tab Tải video
        isVideoStreamRunning = false;
        clearInterval(pollInterval);
        resetUploadedVideoUI();
        fetch('/stop_stream/video').then(() => {
            setTimeout(() => fetch('/delete_video', { method: 'POST' }), 500);
        }).catch(() => {});

        if (mediaTitle) mediaTitle.innerText = "Camera trực tiếp (Live Stream)";
        if (statusBadge) {
            statusBadge.innerText = "CAMERA SẴN SÀNG";
            statusBadge.className = "status-badge live";
        }

        const mainImg = document.getElementById('main_preview');
        if (!mainImg.src || mainImg.src.indexOf('/video_feed/obs') === -1) {
            mainImg.src = "";
            hideMediaPlaceholder(false);
            clearDisplayRoiCanvas();
            startStream('obs', 0);
        }
        if (typeof loadCamerasList === 'function') {
            loadCamerasList();
        }
    } else if (mode === 'video') {
        clearInterval(pollInterval);
        if (mediaTitle) mediaTitle.innerText = "Video giám sát AI";
        fetch('/stop_stream/obs').catch(() => {});

        const mainImg = document.getElementById('main_preview');
        const thumb = document.getElementById('thumb_video');
        if (hasUploadedVideoFile() && thumb && thumb.src && thumb.src.startsWith('data:image')) {
            if (statusBadge) {
                statusBadge.innerText = "VIDEO SẴN SÀNG";
                statusBadge.className = "status-badge";
            }
            mainImg.src = thumb.src;
            hideMediaPlaceholder(true);
            setTimeout(drawSavedRoiOnDisplay, 100);
        } else {
            resetUploadedVideoUI();
            if (statusBadge) {
                statusBadge.innerText = "CHỜ NGUỒN PHÁT";
                statusBadge.className = "status-badge";
            }
            mainImg.src = "";
            clearDisplayRoiCanvas();
            hideMediaPlaceholder(false);
        }
    }
}

function hideMediaPlaceholder(hasContent) {
    const placeholder = document.getElementById('media_placeholder');
    if (placeholder) {
        placeholder.style.display = hasContent ? 'none' : 'flex';
    }
}

// Biến theo dõi trạng thái luồng video đang phát
let isVideoStreamRunning = false;

// Tải video lên
async function uploadVideoPreview(event) {
    const file = event.target.files[0];
    if (!file) return;

    // Giới hạn kích thước tối đa 2 GB ngay ở phía trình duyệt
    const MAX_FILE_SIZE = 2 * 1024 * 1024 * 1024;
    if (file.size > MAX_FILE_SIZE) {
        alert("Dung lượng video vượt quá giới hạn tối đa cho phép (2 GB)!\nVui lòng chọn tệp video có dung lượng nhỏ hơn.");
        event.target.value = "";
        return;
    }

    if (isVideoStreamRunning) {
        isVideoStreamRunning = false;
        fetch('/stop_stream/video').catch(() => {});
    }

    const statusText = document.getElementById('vid_status_text');
    if (statusText) statusText.innerText = "Đang xử lý tải video...";

    const formData = new FormData();
    formData.append('video', file);

    try {
        const res = await fetch('/upload_video', { method: 'POST', body: formData });
        if (!res.ok) {
            const errData = await res.json().catch(() => ({}));
            const errMsg = errData.message || (res.status === 413 ? "Dung lượng video vượt quá giới hạn (2 GB)!" : "Lỗi tải video.");
            alert(errMsg);
            if (statusText) statusText.innerText = errMsg;
            event.target.value = "";
            return;
        }

        const data = await res.json();

        if (data.frame) {
            const mainImg = document.getElementById('main_preview');
            mainImg.src = data.frame;

            const thumb = document.getElementById('thumb_video');
            thumb.src = data.frame;
            thumb.style.display = 'block';

            event.target.closest('.upload-zone').classList.add('has-file');
            if (statusText) statusText.innerText = file.name;

            const badge = document.getElementById('media_status_badge');
            if (badge && !isMonitoring) {
                badge.innerText = "VIDEO SẴN SÀNG";
                badge.className = "status-badge";
            }

            hideMediaPlaceholder(true);
            setTimeout(drawSavedRoiOnDisplay, 100);
        } else {
            const msg = data.message || "Không thể đọc khung hình từ video. Vui lòng thử lại với video khác.";
            alert(msg);
            if (statusText) statusText.innerText = "Lỗi đọc video";
            event.target.value = "";
        }
    } catch (err) {
        console.error("Lỗi tải video:", err);
        if (statusText) statusText.innerText = "Lỗi tải video. Hãy thử lại.";
    }
}

// Xóa video đã chọn
function clearMedia(event) {
    if (event) {
        event.preventDefault();
        event.stopPropagation();
    }
    resetUploadedVideoUI();

    const mainImg = document.getElementById('main_preview');
    if (mainImg) mainImg.src = "";

    updateAlarmUI(false);
    if (isMonitoring) stopMonitor();
    isVideoStreamRunning = false;
    clearInterval(pollInterval);
    clearDisplayRoiCanvas();
    hideMediaPlaceholder(false);

    const badge = document.getElementById('media_status_badge');
    if (badge && currentMode === 'video') {
        badge.innerText = "CHỜ NGUỒN PHÁT";
        badge.className = "status-badge";
    }

    fetch('/stop_stream/video').then(() => {
        setTimeout(() => fetch('/delete_video', { method: 'POST' }), 500);
    }).catch(() => {});
}

// Giám sát
function startMonitor() {
    if (!savedRoiPoints || savedRoiPoints.length < 3) {
        alert("Vui lòng vẽ và lưu Vùng nguy hiểm (ROI) trước khi bắt đầu giám sát!");
        return;
    }
    if (currentMode === 'video') {
        const videoInput = document.getElementById('input_video');
        if (!videoInput || !videoInput.files[0]) {
            alert("Vui lòng tải video lên trước khi bắt đầu giám sát!");
            return;
        }
        isMonitoring = true;
        updateMonitorButtonUI();
        if (!isVideoStreamRunning) {
            isVideoStreamRunning = true;
            startStream('video', 1);
        } else {
            // Luồng video đã chạy sẵn, chỉ cần bật cờ AI để nhận diện ngay tại thời điểm hiện tại
            fetch('/set_ai/video?ai=1').catch(() => {});
        }
    } else if (currentMode === 'live') {
        isMonitoring = true;
        updateMonitorButtonUI();
        const mainImg = document.getElementById('main_preview');
        if (!mainImg.src || mainImg.src.indexOf('/video_feed/obs') === -1) {
            startStream('obs', 1);
        } else {
            fetch('/set_ai/obs?ai=1').catch(() => {});
        }
    }
}

function handleVideoStreamEnded() {
    clearInterval(pollInterval);
    pollInterval = null;
    isVideoStreamRunning = false;
    isMonitoring = false;
    forceStopAlarmAudio();
    updateMonitorButtonUI();
    updateAlarmUI(false);

    if (currentMode === 'video') {
        const badge = document.getElementById('media_status_badge');
        if (badge) {
            badge.innerText = hasUploadedVideoFile() ? "VIDEO SẴN SÀNG" : "CHỜ NGUỒN PHÁT";
            badge.className = "status-badge";
        }

        const mainImg = document.getElementById('main_preview');
        const thumb = document.getElementById('thumb_video');
        if (mainImg && hasUploadedVideoFile() && thumb && thumb.src && thumb.src.startsWith('data:image')) {
            mainImg.src = thumb.src;
            hideMediaPlaceholder(true);
            setTimeout(drawSavedRoiOnDisplay, 100);
        }
    }
}

function startStream(type, ai) {
    if (typeof isTabBlocked === 'function' && isTabBlocked()) return;
    const conf = currentConfValue;
    fetch(`/start_stream/${type}?conf=${conf}&ai=${ai}`).then(() => {
        const mainImg = document.getElementById('main_preview');
        mainImg.src = `/video_feed/${type}?t=${new Date().getTime()}`;
        hideMediaPlaceholder(true);

        setTimeout(drawSavedRoiOnDisplay, 200);

        clearInterval(pollInterval);
        pollInterval = setInterval(async () => {
            if (typeof isTabBlocked === 'function' && isTabBlocked()) return;
            try {
                const res = await fetch(`/get_data/${type}`);
                if (res.ok) {
                    const data = await res.json();
                    const logBox = document.getElementById('events_log');
                    if (logBox && data.text) {
                        logBox.innerHTML = data.text;
                    }

                    if (type === 'video' && data.stream_active === false) {
                        handleVideoStreamEnded();
                        return;
                    }

                    if (isMonitoring) {
                        updateAlarmUI(data.alarm);
                    } else {
                        updateAlarmUI(false);
                    }
                }
            } catch (e) {
                console.warn("Lỗi đọc dữ liệu luồng:", e);
            }
        }, 500);
    }).catch(e => console.error("Lỗi start_stream:", e));
}

function stopMonitor() {
    isMonitoring = false;
    forceStopAlarmAudio();
    updateMonitorButtonUI();

    const streamType = currentMode === 'live' ? 'obs' : 'video';
    // Không dừng luồng video (không gọi stop_stream) để hình ảnh vẫn chạy liên tục; chỉ tắt AI
    fetch(`/set_ai/${streamType}?ai=0`).catch(() => {});

    updateAlarmUI(false);

    const badge = document.getElementById('media_status_badge');
    if (badge) {
        if (currentMode === 'video') {
            badge.innerText = hasUploadedVideoFile() ? "VIDEO SẴN SÀNG" : "CHỜ NGUỒN PHÁT";
            badge.className = "status-badge";
        } else {
            badge.innerText = "CAMERA SẴN SÀNG";
            badge.className = "status-badge live";
        }
    }

    setTimeout(async () => {
        try {
            const res = await fetch('/get_events');
            if (res.ok) {
                const data = await res.json();
                const logBox = document.getElementById('events_log');
                if (logBox && data.text) {
                    logBox.innerHTML = data.text;
                }
            }
        } catch (e) {}
    }, 500);

    setTimeout(drawSavedRoiOnDisplay, 100);
}

function updateMonitorButtonUI() {
    const btn = document.getElementById('btn_monitor_toggle');
    const txt = document.getElementById('monitor_text');
    const icon = document.getElementById('monitor_icon');
    const badge = document.getElementById('media_status_badge');

    if (isMonitoring) {
        btn.classList.remove('btn-monitor-start');
        btn.classList.add('btn-monitor-stop');
        txt.innerText = "Dừng giám sát";
        icon.innerHTML = `<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12"></rect></svg>`;
        if (badge) {
            badge.innerText = "ĐANG GIÁM SÁT AI";
            badge.className = "status-badge live";
        }
    } else {
        btn.classList.remove('btn-monitor-stop');
        btn.classList.add('btn-monitor-start');
        txt.innerText = "Bắt đầu giám sát";
        icon.innerHTML = `<svg viewBox="0 0 24 24" fill="currentColor"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>`;
    }
    if (typeof updateHistoryLiveStatus === 'function') {
        updateHistoryLiveStatus();
    }
}
