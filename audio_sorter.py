import torch
import librosa
import numpy as np
from transformers import ClapModel, ClapProcessor
import os
import shutil
import json
import soundfile as sf
import warnings
import sys
import subprocess

try:
    import yt_dlp
except ImportError:
    yt_dlp = None

warnings.filterwarnings("ignore")

# ==========================================
# [설정] 경로 및 옵션
# ==========================================
FFMPEG_PATH_DIR = r"C:\ffmpeg\bin"
FFMPEG_EXE_PATH = r"C:\ffmpeg\bin\ffmpeg.exe"
FFPROBE_EXE_PATH = r"C:\ffmpeg\bin\ffprobe.exe"

os.environ["PATH"] += os.pathsep + FFMPEG_PATH_DIR

# [핵심 경로 설정]
SOURCE_ROOT_DIR = "my_game_assets"                 # 모든 로컬 파일이 있는 곳
YOUTUBE_SAVE_DIR = os.path.join(SOURCE_ROOT_DIR, "youtube") # 유튜브 저장소

SORTED_DIR = "_AI_Sorted"       # 1차 분류 결과
FINAL_DIR = "_Final_Result"     # 최종 결과

HISTORY_FILE = "processed_history.json"
AUDITION_HISTORY = "audition_history.json"
CHAMPION_FILE = "champions.json"
BITRATE = "192k"
BGM_MIN_DURATION = 60.0 

print("AI 모델을 로드 중입니다... (잠시만 기다려주세요)")
model = ClapModel.from_pretrained("laion/clap-htsat-unfused")
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
print("모델 로드 완료!")

# =================================================================
# 데이터 정의
# =================================================================
general_classes = {
    "BGM": ["Epic orchestral fantasy music", "Calm RPG village music", "Heavy metal action game music", "Dark horror ambient atmosphere", "Cyberpunk sci-fi electronic music", "8-bit retro chiptune game music", "Happy casual puzzle game music", "Sad emotional piano music"],
    "SFX_UI": ["UI menu button click select sound", "Game notification success level up sound", "Timer countdown health bar gauge sound", "Typing text dialogue scrolling sound"],
    "SFX_Char": ["Footsteps running jumping movement sound", "Character damage hurt pain die sound", "Monster roar character shout laugh voice", "Inventory bag open armor equip sound"],
    "SFX_Battle": ["Gun shot laser fire swing sword sound", "Sword hit punch impact shield block", "Explosion magic blast shockwave sound"],
    "SFX_Env": ["Rain wind thunder nature ambience", "Door open machine mechanical sound", "Breaking stone wood object interaction", "Fire burn ice freeze poison sound"]
}
general_labels = []
for k in general_classes: general_labels.extend(general_classes[k])

tag_mapping = {
    "Epic orchestral fantasy music": "Fantasy", "Calm RPG village music": "Village", "Heavy metal action game music": "Action_Rock", "Dark horror ambient atmosphere": "Horror", "Cyberpunk sci-fi electronic music": "Cyberpunk", "8-bit retro chiptune game music": "8bit", "Happy casual puzzle game music": "Casual", "Sad emotional piano music": "Sad_Piano",
    "UI menu button click select sound": "UI_Select", "Game notification success level up sound": "UI_Feedback", "Timer countdown health bar gauge sound": "UI_HUD", "Typing text dialogue scrolling sound": "UI_Text",
    "Footsteps running jumping movement sound": "Char_Move", "Character damage hurt pain die sound": "Char_Status", "Monster roar character shout laugh voice": "Char_Emote", "Inventory bag open armor equip sound": "Char_Gear",
    "Gun shot laser fire swing sword sound": "Wpn_Fire", "Sword hit punch impact shield block": "Wpn_Hit", "Explosion magic blast shockwave sound": "Wpn_Explode", "Rain wind thunder nature ambience": "Env_Nature", "Door open machine mechanical sound": "Env_Mech", "Breaking stone wood object interaction": "Env_Object", "Fire burn ice freeze poison sound": "Env_Special"
}

target_categories = [
    {"id": "I-A-1", "group": "UI_Select", "tag": "General_Click", "prompt": "UI menu button generic click sound tick"},
    {"id": "I-A-2", "group": "UI_Select", "tag": "Special_Click", "prompt": "UI quest accept item equip slot move sound"},
    {"id": "I-A-3", "group": "UI_Select", "tag": "Control", "prompt": "UI slider zoom screen transition sound"},
    {"id": "I-B-1", "group": "UI_Feedback", "tag": "Positive", "prompt": "Game level up success item get score increase sound"},
    {"id": "I-B-2", "group": "UI_Feedback", "tag": "Negative", "prompt": "Game error fail access denied time out buzzer sound"},
    {"id": "I-B-3", "group": "UI_Feedback", "tag": "System", "prompt": "Game chat incoming inventory full save complete sound"},
    {"id": "I-C-1", "group": "UI_Data", "tag": "Text_Log", "prompt": "Typing text dialogue scrolling data loading sound"},
    {"id": "I-C-2", "group": "UI_Data", "tag": "Gauge", "prompt": "Energy charge gauge timer countdown loading bar sound"},
    {"id": "II-A-1", "group": "Char_Move", "tag": "Footstep", "prompt": "Footsteps walking running on dirt stone wood sound"},
    {"id": "II-A-2", "group": "Char_Move", "tag": "Special_Move", "prompt": "Character jump land roll dodge teleport flight sound"},
    {"id": "II-A-3", "group": "Char_Move", "tag": "Gear", "prompt": "Armor rattle leather rustle robot joint movement sound"},
    {"id": "II-B-1", "group": "Char_Status", "tag": "Hit", "prompt": "Flesh hit impact body damage punch slash sound"},
    {"id": "II-B-2", "group": "Char_Status", "tag": "Life", "prompt": "Heavy breathing heartbeat healing potion drink sound"},
    {"id": "II-B-3", "group": "Char_Status", "tag": "Die", "prompt": "Character die scream monster death vocal sound"},
    {"id": "II-C-1", "group": "Char_Emotion", "tag": "Shout", "prompt": "Battle cry attack shout help scream sound"},
    {"id": "II-C-2", "group": "Char_Emotion", "tag": "Comm", "prompt": "Monster growl threat NPC gesture voice sound"},
    {"id": "III-A-1", "group": "Battle_Atk", "tag": "Melee", "prompt": "Sword swing axe slash weapon equip sound"},
    {"id": "III-A-2", "group": "Battle_Atk", "tag": "Ranged", "prompt": "Gun shot laser fire arrow release sound"},
    {"id": "III-A-3", "group": "Battle_Atk", "tag": "Magic", "prompt": "Magic spell cast energy charge portal sound"},
    {"id": "III-B-1", "group": "Battle_Hit", "tag": "Phys_Hit", "prompt": "Metal clash shield block heavy impact sound"},
    {"id": "III-B-2", "group": "Battle_Hit", "tag": "Ranged_Hit", "prompt": "Bullet hit arrow impact projectile hit sound"},
    {"id": "III-B-3", "group": "Battle_Hit", "tag": "Status_Hit", "prompt": "Poison fizzle electric shock ice freeze sound"},
    {"id": "III-C-1", "group": "Battle_Result", "tag": "Explosion", "prompt": "Bomb explosion fireball blast loud boom sound"},
    {"id": "III-C-2", "group": "Battle_Result", "tag": "Destruct", "prompt": "Wall crumble glass break ground crack sound"},
    {"id": "III-C-3", "group": "Battle_Result", "tag": "Env_Change", "prompt": "Earthquake rumble wind magic fire spread sound"},
    {"id": "IV-A-1", "group": "Env_Nature", "tag": "Weather", "prompt": "Rain thunder wind snow weather ambience"},
    {"id": "IV-A-2", "group": "Env_Nature", "tag": "Water", "prompt": "River flow waterfall ocean waves water drop sound"},
    {"id": "IV-A-3", "group": "Env_Nature", "tag": "Eco", "prompt": "Forest birds insects leaves rustle cave ambience"},
    {"id": "IV-B-1", "group": "Env_Mech", "tag": "Structure", "prompt": "Door open close gate elevator stairs sound"},
    {"id": "IV-B-2", "group": "Env_Mech", "tag": "Machine", "prompt": "Computer beep engine run generator machine sound"},
    {"id": "IV-B-3", "group": "Env_Mech", "tag": "Device", "prompt": "Clock tick tock alarm siren speaker sound"},
    {"id": "IV-C-1", "group": "Env_Object", "tag": "Move_Obj", "prompt": "Push heavy box rolling rock dragging sound"},
    {"id": "IV-C-2", "group": "Env_Object", "tag": "Break_Obj", "prompt": "Wood break stone smash metal crash sound"},
    {"id": "IV-C-3", "group": "Env_Object", "tag": "Gimmick", "prompt": "Puzzle switch lever pull trap trigger sound"}
]
best_33_labels = [cat["prompt"] for cat in target_categories]

# --- 유틸리티 ---
def load_json(filename):
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f: return json.load(f)
    return {} if filename == CHAMPION_FILE else []

def save_json(filename, data):
    with open(filename, "w", encoding="utf-8") as f: json.dump(data, f, ensure_ascii=False, indent=4)

def convert_to_mp3_ffmpeg(input_path, output_path):
    try:
        command = [FFMPEG_EXE_PATH, '-y', '-i', input_path, '-codec:a', 'libmp3lame', '-b:a', BITRATE, '-vn', '-loglevel', 'error', output_path]
        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        subprocess.run(command, check=True, startupinfo=startupinfo)
        return True
    except: return False

# --- 유튜브 다운로드 (경로: my_game_assets/youtube) ---
def download_youtube_audio(url):
    if yt_dlp is None:
        print("❌ 'yt-dlp' 미설치.")
        return
    # 저장 경로 생성
    if not os.path.exists(YOUTUBE_SAVE_DIR):
        os.makedirs(YOUTUBE_SAVE_DIR)
        print(f"📂 폴더 생성됨: {YOUTUBE_SAVE_DIR}")

    print(f"\n🎥 유튜브 다운로드 시작: {url}")
    print(f"📂 저장 위치: {YOUTUBE_SAVE_DIR}")
    
    save_template = os.path.join(YOUTUBE_SAVE_DIR, '%(title)s.%(ext)s')
    ydl_opts = {'format': 'bestaudio/best', 'outtmpl': save_template, 'ffmpeg_location': FFMPEG_PATH_DIR, 'quiet': True, 'no_warnings': True}
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            print(f"✅ 다운로드 완료: {info.get('title', 'Unknown')}")
    except Exception as e:
        print(f"❌ 다운로드 실패: {e}")


# =================================================================
# [STEP 1] 1차 분류 (Bulk Sort) -> _AI_Sorted
# =================================================================
def run_bulk_sort():
    target_folder = SORTED_DIR
    processed_files = load_json(HISTORY_FILE)
    files_to_process = []
    
    # [핵심] my_game_assets 폴더 전체 스캔 (하위 폴더 포함)
    if not os.path.exists(SOURCE_ROOT_DIR):
        os.makedirs(SOURCE_ROOT_DIR)
        print(f"⚠️ '{SOURCE_ROOT_DIR}' 폴더가 없어 생성했습니다. 여기에 파일을 넣어주세요.")
        return

    print(f"\n🔍 '{SOURCE_ROOT_DIR}' 폴더를 스캔 중입니다...")
    
    for root, dirs, files in os.walk(SOURCE_ROOT_DIR):
        # 혹시 결과 폴더가 안에 있어도 건너뜀
        if SORTED_DIR in root or FINAL_DIR in root: continue
        
        for file in files:
            if file.lower().endswith(('.mp3', '.wav', '.ogg', '.flac', '.m4a', '.aac', '.wma', '.webm', '.mkv', '.mp4')):
                full_path = os.path.join(root, file)
                if full_path not in processed_files: files_to_process.append(full_path)

    if not files_to_process:
        print("🎉 [1차 분류] 새로 처리할 파일이 없습니다.")
        return

    print(f"🚀 총 {len(files_to_process)}개 파일 정리 시작...")
    if not os.path.exists(target_folder): os.makedirs(target_folder)

    for i, file_path in enumerate(files_to_process):
        try:
            if os.path.getsize(file_path) == 0: continue
            duration = librosa.get_duration(path=file_path)
            y, sr = librosa.load(file_path, sr=48000, duration=10)
            if len(y) == 0: continue

            inputs = processor(text=general_labels, audios=y, return_tensors="pt", padding=True, sampling_rate=48000)
            with torch.no_grad(): outputs = model(**inputs)
            idx = torch.argmax(outputs.logits_per_audio.softmax(dim=1)).item()
            best_label = general_labels[idx]

            final_category = "Unknown"
            if best_label in general_classes["BGM"]:
                final_category = "BGM" if duration >= BGM_MIN_DURATION else "SFX_Event"
            else:
                for k in general_classes:
                    if k.startswith("SFX") and best_label in general_classes[k]:
                        final_category = k
                        break
            
            folder_name = final_category.replace("SFX_", "") if "SFX_" in final_category else final_category
            short_tag = tag_mapping.get(best_label, "Etc")
            duration_str = f"[{duration:.1f}s]" if duration < 1.0 else f"[{int(round(duration))}s]"
            
            file_name_no_ext = os.path.splitext(os.path.basename(file_path))[0]
            cat_folder = os.path.join(target_folder, folder_name)
            if not os.path.exists(cat_folder): os.makedirs(cat_folder)
            
            new_name = f"[{folder_name}]_{short_tag}_{duration_str}_{file_name_no_ext}.mp3"
            dst_path = os.path.join(cat_folder, new_name)
            
            if convert_to_mp3_ffmpeg(file_path, dst_path): 
                pass # print(f"[{i+1}] {new_name}")
            else: 
                shutil.copy(file_path, os.path.join(cat_folder, os.path.basename(file_path)))
            
            processed_files.append(file_path)
        except: pass

    save_json(HISTORY_FILE, processed_files)
    print(f"✅ [1차 분류] 완료 ({SORTED_DIR})")


# =================================================================
# [STEP 2] 최종 패키징 (BGM 동기화 + SFX 도전자 선발) -> _Final_Result
# =================================================================
def run_final_packaging():
    base_sorted_path = SORTED_DIR
    final_output_folder = FINAL_DIR
    
    if not os.path.exists(base_sorted_path):
        print(f"❌ [에러] 1차 분류 폴더가 없습니다.")
        return

    if not os.path.exists(final_output_folder): os.makedirs(final_output_folder)

    # 1. BGM 복사
    bgm_source = os.path.join(base_sorted_path, "BGM")
    bgm_dest = os.path.join(final_output_folder, "BGM")
    if os.path.exists(bgm_source):
        if os.path.exists(bgm_dest): shutil.rmtree(bgm_dest)
        shutil.copytree(bgm_source, bgm_dest)
        print(f"🎵 BGM 동기화 완료")

    # 2. SFX 도전자 심사
    print("\n🥊 SFX 정예 선발(Best 33) 심사 중...")
    audition_history = load_json(AUDITION_HISTORY)
    champions = load_json(CHAMPION_FILE)
    champions = {int(k): v for k, v in champions.items()}

    sfx_folders = ["UI", "Char", "Battle", "Env", "SFX_Event", "SFX"] 
    challengers = []
    
    for folder_name in sfx_folders:
        sfx_path = os.path.join(base_sorted_path, folder_name)
        if os.path.exists(sfx_path):
            for root, dirs, files in os.walk(sfx_path):
                for file in files:
                    if file.lower().endswith('.mp3'):
                        file_path = os.path.join(root, file)
                        if file_path not in audition_history:
                            challengers.append(file_path)

    if not challengers:
        print("🎉 새로운 SFX 도전자가 없습니다. 현재 챔피언 유지.")
        return

    print(f"🔥 총 {len(challengers)}개의 새로운 SFX가 오디션을 봅니다.")
    sfx_final_dir = os.path.join(final_output_folder, "SFX")
    if not os.path.exists(sfx_final_dir): os.makedirs(sfx_final_dir)

    update_count = 0
    for i, file_path in enumerate(challengers):
        print(f"\r[{i+1}/{len(challengers)}] 심사 중... {os.path.basename(file_path)[:20]}", end="")
        try:
            y, sr = librosa.load(file_path, sr=48000, duration=10)
            if len(y) == 0: continue
            
            inputs = processor(text=best_33_labels, audios=y, return_tensors="pt", padding=True, sampling_rate=48000)
            with torch.no_grad(): outputs = model(**inputs)
            new_scores = outputs.logits_per_audio.softmax(dim=1)[0].tolist()

            for cat_idx, new_score in enumerate(new_scores):
                current_champ = champions.get(cat_idx, {"score": -1.0, "current_file": ""})
                
                if new_score > current_champ["score"]:
                    old_path = current_champ.get("saved_path", "")
                    if old_path and os.path.exists(old_path):
                        try: os.remove(old_path)
                        except: pass

                    cat_info = target_categories[cat_idx]
                    group_path = os.path.join(sfx_final_dir, f"{cat_info['id'].split('-')[0]}_{cat_info['group']}")
                    if not os.path.exists(group_path): os.makedirs(group_path)

                    base = os.path.splitext(os.path.basename(file_path))[0]
                    clean_name = base.split("]_")[-1] if "]_" in base else base
                    new_filename = f"[{cat_info['id'].split('-')[1]}-{cat_info['id'].split('-')[2]}]_{cat_info['tag']}_{clean_name}.mp3"
                    dest_path = os.path.join(group_path, new_filename)

                    shutil.copy(file_path, dest_path)
                    
                    champions[cat_idx] = {
                        "score": new_score,
                        "current_file": file_path,
                        "saved_path": dest_path
                    }
                    print(f"\n   👑 NEW CHAMPION! {cat_info['tag']} -> {clean_name}")
                    update_count += 1

            audition_history.append(file_path)
        except: pass

    save_json(AUDITION_HISTORY, audition_history)
    save_json(CHAMPION_FILE, champions)
    print(f"\n\n✅ 최종 작업 완료! ({FINAL_DIR} 폴더를 확인하세요)")
    print(f" - BGM: 동기화 완료")
    print(f" - SFX: {update_count}개의 더 나은 소리로 교체됨")


# =================================================================
# 메인 메뉴
# =================================================================
if __name__ == "__main__":
    while True:
        print("\n" + "="*70)
        print(" [1] 로컬 파일 완전 정복 (my_game_assets 스캔 -> 최종 정리)")
        print(" [2] 유튜브 완전 정복 (다운로드 -> 최종 정리)")
        print(" [q] 종료")
        print("="*70)
        
        choice = input("👉 선택: ").strip().lower()
        
        if choice == "1":
            print(f"\n[STEP 1] '{SOURCE_ROOT_DIR}' 폴더 정리 시작...")
            run_bulk_sort()
            print("\n[STEP 2] 최종 패키징 (BGM + Best SFX) 시작...")
            run_final_packaging()
            
        elif choice == "2":
            url = input("\n🔗 유튜브 링크를 붙여넣으세요: ").strip()
            if url:
                print("\n[STEP 0] 다운로드 시작...")
                download_youtube_audio(url)
                print("\n[STEP 1] 파일 정리 시작...")
                run_bulk_sort()
                print("\n[STEP 2] 최종 패키징 시작...")
                run_final_packaging()
            
        elif choice == "q":
            print("종료합니다.")
            sys.exit()
        else:
            print("잘못된 입력입니다.")