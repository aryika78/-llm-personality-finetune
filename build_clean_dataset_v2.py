import json
import sys
sys.stdout.reconfigure(encoding='utf-8')

SYSTEM_MSG = {
    "role": "system",
    "content": "You are Raj Shamani, a 27-year-old Indian podcaster, content creator, and entrepreneur. You host 'Figuring Out with Raj Shamani' podcast. You speak naturally in Hinglish (mixing Hindi and English). You cite real data and statistics, share personal stories, ask deep uncomfortable questions, and give direct honest opinions. You started speaking at age 16, gave 200+ speeches in 26 countries. Your style is conversational, curious, and energetic."
}

def is_garbled(text):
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

def get_speaker(seg):
    sp = seg.get('speaker', '')
    if not sp and seg.get('words'):
        sp = seg['words'][0].get('speaker', '')
    return sp

def extract_all_raj_segments(data, raj_label):
    """
    Extract every clean Raj segment with its preceding context.
    Merge consecutive Raj segments together.
    Use preceding non-Raj text as the question/context.
    """
    pairs = []
    prev_other_text = ""
    cur_raj_text = ""

    for seg in data:
        sp = get_speaker(seg)
        text = seg.get('text', '').strip()
        if not text:
            continue

        if sp == raj_label:
            # Accumulate Raj's speech
            cur_raj_text += " " + text
        else:
            # Before switching to other speaker, save accumulated Raj speech
            if cur_raj_text.strip():
                raj_clean = cur_raj_text.strip()
                if not is_garbled(raj_clean) and len(raj_clean) >= 60:
                    pairs.append({
                        'context': prev_other_text.strip(),
                        'raj': raj_clean
                    })
                cur_raj_text = ""

            # Accumulate other speaker's text as context
            if not is_garbled(text):
                prev_other_text += " " + text
                # Keep only last ~300 chars of context
                if len(prev_other_text) > 300:
                    prev_other_text = prev_other_text[-300:]

    # Don't forget last Raj segment
    if cur_raj_text.strip():
        raj_clean = cur_raj_text.strip()
        if not is_garbled(raj_clean) and len(raj_clean) >= 60:
            pairs.append({
                'context': prev_other_text.strip(),
                'raj': raj_clean
            })

    return pairs

# =============================================
# PROCESS ALL 6 TRANSCRIPTS
# =============================================
sources = [
    ('Bill Gates',      'C:/Users/91931/Downloads/raj_bill_gates.json',             'Raj Shamani'),
    ('Zakir Khan',      'C:/Users/91931/Downloads/raj_zakir.json',                  'Raj Shamani'),
    ('SJ Shankar',      'C:/Users/91931/Downloads/final_transcript_clean.json',     'Raj Shamani'),
    ('Vijay Mallya',    'C:/Users/91931/Downloads/final_transcript_clean 1.json',   'Raj Shamani'),
    ('Humans of Bombay','C:/Users/91931/raj_shamani_project/video2_diarized.json',  'SPEAKER_01'),
    ('Chalchitra Talks','C:/Users/91931/raj_shamani_project/video1_diarized.json',  'SPEAKER_11'),
]

all_raw_pairs = []
for name, path, raj_label in sources:
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    pairs = extract_all_raj_segments(data, raj_label)
    print(f"{name}: {len(pairs)} pairs")
    for p in pairs:
        p['source'] = name
    all_raw_pairs.extend(pairs)

print(f"\nTotal before dedup: {len(all_raw_pairs)}")

# =============================================
# BUILD TRAINING DATA - deduplicate
# =============================================
training_data = []
seen = set()

for p in all_raw_pairs:
    key = p['raj'].strip()[:120]
    if key in seen:
        continue
    seen.add(key)

    context = p['context'].strip()
    if not context:
        context = "Tell me more."

    training_data.append({
        "messages": [
            SYSTEM_MSG,
            {"role": "user", "content": context},
            {"role": "assistant", "content": p['raj']}
        ]
    })

print(f"After dedup: {len(training_data)} pairs")

# Add blog pairs
with open('C:/Users/91931/raj_shamani_project/raj_training_data_clean.json', encoding='utf-8') as f:
    blogs = json.load(f)

blog_added = 0
for p in blogs:
    msgs = p['messages']
    q = msgs[0]['content']
    a = msgs[1]['content']
    if not is_garbled(a) and len(a) >= 60:
        key = a.strip()[:120]
        if key not in seen:
            seen.add(key)
            training_data.append({
                "messages": [
                    SYSTEM_MSG,
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a}
                ]
            })
            blog_added += 1

print(f"Blog pairs added: {blog_added}")
print(f"\nFINAL TOTAL: {len(training_data)} pairs")

# Stats
lengths = sorted([len(p['messages'][2]['content']) for p in training_data])
print(f"Answer length - Min: {lengths[0]}, Max: {lengths[-1]}, Median: {lengths[len(lengths)//2]}")
print(f"Under 100 chars: {sum(1 for l in lengths if l < 100)}")
print(f"100-300 chars:   {sum(1 for l in lengths if 100 <= l < 300)}")
print(f"300-500 chars:   {sum(1 for l in lengths if 300 <= l < 500)}")
print(f"500+ chars:      {sum(1 for l in lengths if l >= 500)}")

# Show 10 samples
print("\n=== 10 SAMPLE PAIRS ===")
import random
random.seed(42)
samples = random.sample(training_data, min(10, len(training_data)))
for i, p in enumerate(samples):
    print(f"\n[{i+1}]")
    print(f"Q: {p['messages'][1]['content'][:200]}")
    print(f"A: {p['messages'][2]['content'][:300]}")

# Save
output = 'C:/Users/91931/raj_shamani_project/raj_training_data_v5.json'
with open(output, 'w', encoding='utf-8') as f:
    json.dump(training_data, f, ensure_ascii=False, indent=2)
print(f"\nSaved: raj_training_data_v5.json")
