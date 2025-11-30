import torch
import librosa
import numpy as np
from transformers import ClapModel, ClapProcessor
import os
import shutil
import json
import soundfile as sf
import warnings
from pydub import AudioSegment
import sys

# yt-dlp가 없어도 1번(로컬 정리) 기능은 작동하도록 예외 처리
try:
    import yt_dlp
except ImportError:
    yt_dlp = None

# 경고 메시지 숨김
warnings.filterwarnings("ignore")

# ==========================================
# [설정] FFmpeg 경로 및 옵션
# ==========================================
# 설치하신 FFmpeg 경로 (C:\ffmpeg\bin이 맞는지 확인하세요!)
FFMPEG_PATH_DIR = r"C:\ffmpeg\bin"
FFMPEG_EXE_PATH = r"C:\ffmpeg\bin\ffmpeg.exe"
FFPROBE_EXE_PATH = r"C:\ffmpeg\bin\ffprobe.exe"

# Pydub 설정
AudioSegment.converter = FFMPEG_EXE_PATH
AudioSegment.ffprobe   = FFPROBE_EXE_PATH
os.environ["PATH"] += os.pathsep + FFMPEG_PATH_DIR

# 분류 설정
MULTI_LABEL_COUNT = 2       
CONFIDENCE_THRESHOLD = 0.15 
SOURCE_DIRECTORY = "."      
HISTORY_FILE = "processed_history.json"
TARGET_FORMAT = "mp3"
BITRATE = "192k"
# ==========================================

print("AI 모델을 로드 중입니다... (잠시만 기다려주세요)")
model = ClapModel.from_pretrained("laion/clap-htsat-unfused")
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
print("모델 로드 완료!")

# ---------------------------------------------------------
# 카테고리 & 태그
# ---------------------------------------------------------
classes = {
    "BGM": [
        "Epic orchestral fantasy music", "Calm RPG village music", "Heavy metal action game music",
        "Dark horror ambient atmosphere", "Cyberpunk sci-fi electronic music", "8-bit retro chiptune game music",
        "Happy casual puzzle game music", "Sad emotional piano music"
    ],
    "SFX": [
        "Explosion bomb boom sound", "Cartoon jump bounce sound", "Water bubble pop splash sound",
        "UI button click menu sound", "Coin item pickup success chime", "Laser gun shoot fire sound",
        "Sword knife slash hit sound", "Magic spell cast fantasy sound", "Footsteps walking running sound",
        "Door open close creak sound", "Monster creature roar growl"
    ]
}

tag_mapping = {
    "Epic orchestral fantasy music": "Fantasy", "Calm RPG village music": "Village",
    "Heavy metal action game music": "Action_Rock", "Dark horror ambient atmosphere": "Horror",
    "Cyberpunk sci-fi electronic music": "Cyberpunk", "8-bit retro chiptune game music": "8bit",
    "Happy casual puzzle game music": "Casual", "Sad emotional piano music": "Sad_Piano",
    "Explosion bomb boom sound": "Explosion", "Cartoon jump bounce sound": "Jump",
    "Water bubble pop splash sound": "Bubble_Water", "UI button click menu sound": "UI_Click",
    "Coin item pickup success chime": "Item_Get", "Laser gun shoot fire sound": "Weapon_Gun",
    "Sword knife slash hit sound": "Weapon_Melee", "Magic spell cast fantasy sound": "Magic",
    "Footsteps walking running sound": "Footstep", "Door open close creak sound": "Door_Object",
    "Monster creature roar growl": "Monster"
}

all_labels = []
for category in classes:
    all_labels.extend(classes[category])

# --- 기록 관리 ---
def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_history(history_list):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history_list, f, ensure_ascii=False, indent=4)

# --- 유튜브 다운로드 ---
def download_youtube_audio(url):
    if yt_dlp is None:
        print("❌ 'yt-dlp' 라이브러리가 설치되지 않았습니다.")
        print("   터미널에 'pip install yt-dlp'를 입력하여 설치해주세요.")
        return

    print(f"\n🎥 유튜브 다운로드 시작: {url}")
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': '%(title)s.%(ext)s',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'ffmpeg_location': FFMPEG_PATH_DIR,
        'quiet': True,
        'no_warnings': True
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            print(f"✅ 다운로드 완료: {info.get('title', 'Unknown')}")
    except Exception as e:
        print(f"❌ 다운로드 실패: {e}")

# --- 파일 유효성 검사 ---
def check_file_validity(file_path):
    if os.path.getsize(file_path) == 0: return False, "0바이트"
    try:
        try:
            info = sf.info(file_path)
            if info.duration < 0.1: return False, "너무 짧음"
        except: pass
        
        try:
            y, sr = librosa.load(file_path, sr=48000, duration=10)
        except: return False, "로드 실패"
        
        if len(y) == 0: return False, "데이터 없음"
        if np.sqrt(np.mean(y**2)) < 0.0005: return False, "무음"
        return True, "정상"
    except: return False, "손상됨"

# --- AI 분석 ---
def classify_audio_multi(file_path):
    is_valid, reason = check_file_validity(file_path)
    if not is_valid:
        print(f"🗑️ [삭제] {os.path.basename(file_path)} -> {reason}")
        try: os.remove(file_path)
        except: pass
        return "DELETED", [], 0, 0

    try:
        total_duration = librosa.get_duration(path=file_path)
        audio_sample, sample_rate = librosa.load(file_path, sr=48000, duration=10)
        inputs = processor(text=all_labels, audios=audio_sample, return_tensors="pt", padding=True, sampling_rate=48000)

        with torch.no_grad():
            outputs = model(**inputs)

        probs = outputs.logits_per_audio.softmax(dim=1)
        top_probs, top_indices = torch.topk(probs, k=MULTI_LABEL_COUNT, dim=1)
        
        found_labels = []
        best_score = top_probs[0][0].item()

        for i in range(MULTI_LABEL_COUNT):
            score = top_probs[0][i].item()
            if score >= CONFIDENCE_THRESHOLD:
                idx = top_indices[0][i].item()
                found_labels.append(all_labels[idx])
        
        return "SUCCESS", found_labels, best_score, total_duration

    except Exception as e:
        if "allocate" in str(e).lower():
            try: os.remove(file_path)
            except: pass
            return "DELETED", [], 0, 0
        return "ERROR", [], 0, 0

# --- 폴더 정리 ---
def organize_files(source_folder):
    target_folder = os.path.join(source_folder, "_AI_Sorted")
    processed_files = load_history()
    files_to_process = []
    
    print("\n🔍 폴더 스캔 중...")
    for root, dirs, files in os.walk(source_folder):
        if "_AI_Sorted" in root: continue
        for file in files:
            if file.lower().endswith(('.mp3', '.wav', '.ogg', '.flac', '.m4a', '.aac', '.wma', '.webm')):
                full_path = os.path.join(root, file)
                if full_path in processed_files: continue
                files_to_process.append(full_path)

    if not files_to_process:
        print("🎉 정리할 새로운 파일이 없습니다.")
        return

    print(f"총 {len(files_to_process)}개의 파일을 분석합니다.\n")
    if not os.path.exists(target_folder): os.makedirs(target_folder)

    for i, file_path in enumerate(files_to_process):
        file_name = os.path.basename(file_path)
        
        status, labels, confidence, duration = classify_audio_multi(file_path)
        
        if status != "SUCCESS" or not labels:
            continue

        primary_label = labels[0]
        main_category = "Unknown"
        if primary_label in classes["BGM"]: main_category = "BGM"
        elif primary_label in classes["SFX"]: main_category = "SFX"

        tag_list = []
        for lbl in labels:
            if (main_category == "BGM" and lbl in classes["BGM"]) or \
               (main_category == "SFX" and lbl in classes["SFX"]):
                short_tag = tag_mapping.get(lbl, lbl.replace(" ", "_"))
                tag_list.append(short_tag)
        
        tag_list = list(dict.fromkeys(tag_list)) 
        final_tag_str = "_&_".join(tag_list)

        if duration < 1.0: duration_str = f"[{duration:.1f}s]"
        else: duration_str = f"[{int(round(duration))}s]"

        file_name_no_ext = os.path.splitext(file_name)[0]
        category_folder = os.path.join(target_folder, main_category)
        if not os.path.exists(category_folder): os.makedirs(category_folder)

        try:
            new_name_mp3 = f"[{main_category}]_{final_tag_str}_{duration_str}_{file_name_no_ext}.mp3"
            save_path_mp3 = os.path.join(category_folder, new_name_mp3)
            
            sound = AudioSegment.from_file(file_path)
            sound.export(save_path_mp3, format="mp3", bitrate=BITRATE)
            print(f"[{i+1}/{len(files_to_process)}] {new_name_mp3}")
        except Exception as e:
            print(f"⚠️ 변환 실패 -> 원본 유지: {file_name}")
            original_ext = os.path.splitext(file_name)[1].lower().replace(".", "")
            new_name_orig = f"[{main_category}]_{final_tag_str}_{duration_str}_{file_name_no_ext}.{original_ext}"
            shutil.copy(file_path, os.path.join(category_folder, new_name_orig))

        processed_files.append(file_path)

    save_history(processed_files)
    print("\n✅ 모든 작업 완료!")

if __name__ == "__main__":
    while True:
        print("\n" + "="*50)
        print(" [1] 내 컴퓨터 파일 정리하기 (기존 파일)")
        print(" [2] 유튜브 다운로드 후 정리하기")
        print(" [q] 종료")
        print("="*50)
        
        choice = input("👉 번호를 선택하세요: ").strip().lower()
        
        if choice == "1":
            print("\n📂 현재 폴더의 파일들을 정리합니다...")
            organize_files(SOURCE_DIRECTORY)
            break
            
        elif choice == "2":
            url = input("\n🔗 유튜브 링크(영상/재생목록)를 붙여넣으세요: ").strip()
            if url:
                download_youtube_audio(url)
                print("\n⬇️ 다운로드가 끝났습니다. 분류를 시작합니다...")
                organize_files(SOURCE_DIRECTORY)
            break
            
        elif choice == "q":
            print("종료합니다.")
            sys.exit()
            
        else:
            print("잘못된 입력입니다. 1 또는 2를 눌러주세요.")