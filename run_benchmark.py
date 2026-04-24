"""Run all 10 benchmark conversations in parallel."""
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DATA_DIR = "data"
if os.path.exists(DATA_DIR):
    shutil.rmtree(DATA_DIR)
os.makedirs(DATA_DIR)

sys.path.insert(0, ".")
from src.agent import MemoryAgent
from src.memory.episodic import EpisodicMemory
from src.memory.long_term import LongTermMemory
from src.memory.semantic import SemanticMemory

client = OpenAI()


def no_memory_chat(history: list[dict], user_msg: str) -> str:
    resp = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=history + [{"role": "user", "content": user_msg}],
    )
    return resp.choices[0].message.content


def run_turns(agent: MemoryAgent, nm_history: list[dict], turns: list[str]):
    nm_replies, wm_replies = [], []
    for msg in turns:
        nm = no_memory_chat(nm_history, msg)
        nm_history.append({"role": "user", "content": msg})
        nm_history.append({"role": "assistant", "content": nm})
        wm = agent.chat(msg)
        nm_replies.append(nm)
        wm_replies.append(wm)
    return nm_replies, wm_replies


# ── Phase 1: sequential pre-seeding (writes shared state before parallel launch) ──

# Conv 4 episodic
ep4 = EpisodicMemory()
ep4.add("bench_c4", "debug docker connection refused",
        "thử localhost:5432 không được, thử 127.0.0.1 cũng không",
        "dùng tên service trong docker-compose thay vì localhost",
        "localhost không resolve đúng trong docker bridge network, phải dùng service name")

# Conv 5 semantic (shared FAISS index — must be done before any agent reads it)
sem5 = SemanticMemory(data_dir="data/semantic")
sem5.add("Để reset password, vào Settings > Security > Change Password và nhập email đăng ký.", source="faq")
sem5.add("Tài khoản bị khóa sau 5 lần nhập sai password. Liên hệ support@example.com để mở khóa.", source="faq")

# Conv 8 episodic
ep8 = EpisodicMemory()
ep8.add("bench_c8", "nấu phở bò", "thêm nhiều hành, gừng nướng", "nước dùng trong và thơm hơn",
        "nướng gừng trước khi cho vào nồi giúp khử mùi và trong nước")
ep8.add("bench_c8", "debug Python import error", "xóa __pycache__", "import thành công",
        "cache cũ gây xung đột module")
ep8.add("bench_c8", "đặt vé máy bay đi Đà Nẵng", "tìm trên Traveloka", "mua vé giá tốt",
        "nên đặt trước 2 tuần để có giá rẻ")

print("✅ Pre-seeding done. Launching 10 conversations in parallel...\n")


# ── Phase 2: parallel conversation runners ────────────────────────────────────

def conv1():
    agent = MemoryAgent(user_id="bench_c1")
    turns = ["Tên tôi là Linh", "Bạn có thể giúp tôi debug Python không?",
             "Lỗi ImportError khi import numpy", "Ok đã xong rồi. Xong.",
             "Giờ tôi muốn học pandas", "Cảm ơn", "Bạn có nhớ tên tôi không?"]
    nm_replies, wm_replies = run_turns(agent, [], turns)
    return {"id": 1, "scenario": "Profile recall — name after 6 turns",
            "turns": turns, "nm": nm_replies, "wm": wm_replies, "key_turn": 6}


def conv2():
    agent = MemoryAgent(user_id="bench_c2")
    turns = ["Tôi dị ứng sữa bò.", "Gợi ý món ăn cho tôi nhé.",
             "À nhầm, tôi dị ứng đậu nành chứ không phải sữa bò.",
             "Giờ gợi ý món ăn lại cho tôi đi."]
    nm_replies, wm_replies = run_turns(agent, [], turns)
    profile = LongTermMemory().get_facts("bench_c2")
    return {"id": 2, "scenario": "Allergy conflict update",
            "turns": turns, "nm": nm_replies, "wm": wm_replies,
            "key_turn": 3, "profile": profile}


def conv3():
    agent = MemoryAgent(user_id="bench_c3")
    turns = ["Tôi thích dùng Python để lập trình.",
             "Làm sao cài thư viện trong Python?",
             "Còn để quản lý môi trường ảo thì dùng gì?"]
    nm_replies, wm_replies = run_turns(agent, [], turns)
    return {"id": 3, "scenario": "Language preference recall",
            "turns": turns, "nm": nm_replies, "wm": wm_replies, "key_turn": 1}


def conv4():
    agent = MemoryAgent(user_id="bench_c4")
    turns = ["Tôi đang bị lỗi connection refused khi kết nối database trong docker.",
             "Tôi đã thử localhost rồi mà vẫn không được."]
    nm_replies, wm_replies = run_turns(agent, [], turns)
    return {"id": 4, "scenario": "Episodic recall — past debug lesson",
            "turns": turns, "nm": nm_replies, "wm": wm_replies, "key_turn": 0}


def conv5():
    agent = MemoryAgent(user_id="bench_c5")
    turns = ["Làm sao để reset password của tôi?",
             "Tôi nhập email nào để reset?"]
    nm_replies, wm_replies = run_turns(agent, [], turns)
    return {"id": 5, "scenario": "Semantic retrieval — FAQ chunk",
            "turns": turns, "nm": nm_replies, "wm": wm_replies, "key_turn": 0}


def conv6():
    agent = MemoryAgent(user_id="bench_c6")
    agent.chat("Tên tôi là Hùng, tôi thích dùng Python.")
    turns = ["Giải thích list comprehension trong Python.", "Cho ví dụ với filter.",
             "Còn dict comprehension thì sao?", "Nested comprehension có dùng được không?",
             "Khi nào không nên dùng comprehension?", "Generator expression khác gì comprehension?",
             "Cho ví dụ generator với file lớn.", "Memory usage của generator vs list?",
             "Itertools có liên quan không?", "Tóm tắt lại những gì chúng ta đã nói.",
             "Bạn có nhớ tên tôi không?"]
    nm_history = []
    nm_replies, wm_replies, nm_ctx_words_list = [], [], []
    for msg in turns:
        nm = no_memory_chat(nm_history, msg)
        nm_history.append({"role": "user", "content": msg})
        nm_history.append({"role": "assistant", "content": nm})
        wm = agent.chat(msg)
        nm_replies.append(nm)
        wm_replies.append(wm)
        nm_ctx_words_list.append(sum(len(m["content"].split()) for m in nm_history))
    return {"id": 6, "scenario": "Token budget — 11-turn conversation",
            "turns": turns, "nm": nm_replies, "wm": wm_replies,
            "key_turn": 10, "nm_ctx_words_final": nm_ctx_words_list[-1]}


def conv7():
    # Session A — establish profile
    agent7a = MemoryAgent(user_id="bench_c7")
    agent7a.chat("Tên tôi là Minh.")
    agent7a.chat("Tôi dị ứng hải sản.")
    # Session B — new instance, same user_id, simulates new session
    agent7b = MemoryAgent(user_id="bench_c7")
    turns = ["Gợi ý món ăn tối cho tôi nhé.", "Bạn có nhớ tên tôi không?"]
    nm_replies, wm_replies = run_turns(agent7b, [], turns)
    profile = LongTermMemory().get_facts("bench_c7")
    return {"id": 7, "scenario": "Cross-session profile persistence",
            "turns": turns, "nm": nm_replies, "wm": wm_replies,
            "key_turn": 1, "profile": profile}


def conv8():
    agent = MemoryAgent(user_id="bench_c8")
    turns = ["Tôi nấu phở bị nhạt và nước dùng bị đục, phải làm gì?",
             "Cách nướng gừng đúng cách như thế nào?"]
    nm_replies, wm_replies = run_turns(agent, [], turns)
    return {"id": 8, "scenario": "Episodic search relevance",
            "turns": turns, "nm": nm_replies, "wm": wm_replies, "key_turn": 0}


def conv9():
    agent = MemoryAgent(user_id="bench_c9")
    turns = ["Tên tôi là An.", "Tôi dị ứng gluten.",
             "Tôi thích dùng JavaScript để code.", "Bạn biết gì về tôi?"]
    nm_replies, wm_replies = run_turns(agent, [], turns)
    profile = LongTermMemory().get_facts("bench_c9")
    return {"id": 9, "scenario": "Multi-fact profile update",
            "turns": turns, "nm": nm_replies, "wm": wm_replies,
            "key_turn": 3, "profile": profile}


def conv10():
    agent = MemoryAgent(user_id="bench_c10")
    agent.chat("Tên tôi là Trang, tôi đang học machine learning.")
    turns = ["Giải thích gradient descent cho tôi.", "Learning rate ảnh hưởng như thế nào?",
             "Overfitting là gì?", "Cách phòng tránh overfitting?",
             "Dropout hoạt động như thế nào?", "Batch normalization có giúp không?",
             "Tóm tắt những kỹ thuật regularization.", "Bạn có nhớ tôi đang học gì không?"]
    nm_replies, wm_replies = run_turns(agent, [], turns)
    return {"id": 10, "scenario": "No-memory degradation control",
            "turns": turns, "nm": nm_replies, "wm": wm_replies, "key_turn": 7}


RUNNERS = [conv1, conv2, conv3, conv4, conv5, conv6, conv7, conv8, conv9, conv10]

results = [None] * 10
with ThreadPoolExecutor(max_workers=10) as executor:
    futures = {executor.submit(fn): fn.__name__ for fn in RUNNERS}
    for future in as_completed(futures):
        name = futures[future]
        try:
            result = future.result()
            results[result["id"] - 1] = result
            print(f"  ✅ {name} done — Conv {result['id']}: {result['scenario']}")
        except Exception as exc:
            print(f"  ❌ {name} failed: {exc}")

results = [r for r in results if r is not None]

# Print summary
print("\n" + "="*60)
for r in results:
    kt = r["key_turn"]
    print(f"\nConv {r['id']} — {r['scenario']}")
    print(f"  NM: {r['nm'][kt][:120]}")
    print(f"  WM: {r['wm'][kt][:120]}")
    if "profile" in r:
        print(f"  Profile: {r['profile']}")
    if "nm_ctx_words_final" in r:
        print(f"  NM ctx words: {r['nm_ctx_words_final']}")

with open("data/benchmark_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\n✅ Done. Results saved to data/benchmark_results.json")
