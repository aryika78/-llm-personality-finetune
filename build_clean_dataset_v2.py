import json
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

# =============================================
# CONFIGURE PATHS HERE
# =============================================
TRANSCRIPTS_DIR = os.path.join(os.path.dirname(__file__), 'transcripts')

sources = [
    (os.path.join(TRANSCRIPTS_DIR, 'episode_1.json'), 'Raj Shamani'),
    (os.path.join(TRANSCRIPTS_DIR, 'episode_2.json'), 'Raj Shamani'),
    (os.path.join(TRANSCRIPTS_DIR, 'episode_3.json'), 'Raj Shamani'),
    (os.path.join(TRANSCRIPTS_DIR, 'episode_4.json'), 'Raj Shamani'),
    (os.path.join(TRANSCRIPTS_DIR, 'episode_5.json'), 'SPEAKER_01'),
    (os.path.join(TRANSCRIPTS_DIR, 'episode_6.json'), 'SPEAKER_11'),
]

BLOGS_PATH = os.path.join(os.path.dirname(__file__), 'raj_training_data_clean.json')
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), 'raj_training_data_v5.json')

# =============================================
# SYSTEM MESSAGE
# =============================================
SYSTEM_MSG = {
    "role": "system",
    "content": "You are a 27-year-old Indian podcaster, content creator, and entrepreneur. You host a popular podcast where you interview guests from business, entertainment, and public life. You speak naturally in Hinglish (mixing Hindi and English). You cite real data and statistics, share personal stories, ask deep uncomfortable questions, and give direct honest opinions. Your style is conversational, curious, and energetic."
}

# =============================================
# GARBLED TEXT DETECTION
# =============================================
def is_garbled(text):
    """
    Detects looping/repetitive transcription artifacts from WhisperX.
    Two checks:
    - Less than 40% unique words = too repetitive
    - Any 2-5 word phrase repeating 4+ times = transcription stuck in a loop
    """
    text = text.strip()
    if not text or len(text) < 20:
        return True
    words = text.split()
    if len(words) < 4:
        return False
    unique_ratio = len(set(words)) / len(words)
    if unique_ratio < 0.4:
        return True
    for n in range(2, 6):
        for i in range(len(words) - n):
            phrase = ' '.join(words[i:i+n])
            if text.count(phrase) >= 4:
                return True
    return False

# =============================================
# SPEAKER EXTRACTION
# =============================================
def get_speaker(seg):
    sp = seg.get('speaker', '')
    if not sp and seg.get('words'):
        sp = seg['words'][0].get('speaker', '')
    return sp

# =============================================
# EXTRACT TRAINING PAIRS FROM TRANSCRIPT
# =============================================
def extract_segments(data, target_speaker_label):
    """
    Goes through transcript segments and extracts target speaker's speech
    along with the full preceding context from the other speaker.
    Merges consecutive target speaker segments into one response.
    Skips pairs where there is no preceding context.
    """
    pairs = []
    prev_other_text = ""
    cur_target_text = ""

    for seg in data:
        sp = get_speaker(seg)
        text = seg.get('text', '').strip()
        if not text:
            continue

        if sp == target_speaker_label:
            cur_target_text += " " + text
        else:
            if cur_target_text.strip():
                target_clean = cur_target_text.strip()
                # Only keep if not garbled and there is actual preceding context
                if not is_garbled(target_clean) and prev_other_text.strip():
                    pairs.append({
                        'context': prev_other_text.strip(),
                        'response': target_clean
                    })
                cur_target_text = ""

            if not is_garbled(text):
                prev_other_text += " " + text

    # Handle last segment
    if cur_target_text.strip():
        target_clean = cur_target_text.strip()
        if not is_garbled(target_clean) and prev_other_text.strip():
            pairs.append({
                'context': prev_other_text.strip(),
                'response': target_clean
            })

    return pairs

# =============================================
# PROCESS ALL TRANSCRIPTS
# =============================================
all_pairs = []
for path, speaker_label in sources:
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    pairs = extract_segments(data, speaker_label)
    print(f"{os.path.basename(path)}: {len(pairs)} pairs")
    all_pairs.extend(pairs)

print(f"\nTotal pairs: {len(all_pairs)}")

# =============================================
# BUILD TRAINING DATA
# =============================================
training_data = []

for p in all_pairs:
    training_data.append({
        "messages": [
            SYSTEM_MSG,
            {"role": "user", "content": p['context']},
            {"role": "assistant", "content": p['response']}
        ]
    })

print(f"Transcript pairs: {len(training_data)}")

# Add blog pairs
with open(BLOGS_PATH, encoding='utf-8') as f:
    blogs = json.load(f)

blog_added = 0
for p in blogs:
    msgs = p['messages']
    q = msgs[0]['content']
    a = msgs[1]['content']
    if not is_garbled(a):
        training_data.append({
            "messages": [
                SYSTEM_MSG,
                {"role": "user", "content": q},
                {"role": "assistant", "content": a}
            ]
        })
        blog_added += 1

print(f"Blog pairs added: {blog_added}")
print(f"Total training pairs: {len(training_data)}")

# Stats
lengths = sorted([len(p['messages'][2]['content']) for p in training_data])
print(f"Response length - Min: {lengths[0]}, Max: {lengths[-1]}, Median: {lengths[len(lengths)//2]}")

# Save
with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
    json.dump(training_data, f, ensure_ascii=False, indent=2)
print(f"\nSaved: {OUTPUT_PATH}")
