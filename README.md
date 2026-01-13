# Kids Story Explainer Video Generator 🎬📚

This project converts **any topic** into a **story-based animated explainer video** using Python and AI.

It is designed to make complex concepts (AI, ML, DSA, etc.) easy and fun to understand for kids and beginners.

---

## 🚀 Features
- Story-driven script generation (paragraph-style storytelling)
- Automatic key concept extraction with simple definitions
- Scene-wise narration using offline TTS
- **Cartoon-style AI image generation (2–3 images per scene)**
- Automatic video composition using MoviePy
- Clean visual layout with top-bar definitions

---

## 🧠 How it Works
1. User enters a topic  
2. GPT extracts the core topic and key concepts  
3. A connected story is generated  
4. Story is split into sentence-based scenes  
5. AI generates cartoon images for each scene  
6. TTS generates narration per scene  
7. MoviePy assembles everything into a final MP4 video  

---

## 🛠 Tech Stack
- Python
- OpenAI (LLMs + Images)
- MoviePy
- Pillow (PIL)
- NumPy
- pyttsx3 (offline TTS)

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python main.py
