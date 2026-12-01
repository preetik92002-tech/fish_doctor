🐟 I built Fish Doctor: an AI that treats every fish in a tank as a patient, not a photo.

Most AI fish-disease tools I found work on ONE photo: upload a picture, get a label.
But a fish has two sides, it hides behind plants, and many illnesses show in HOW it swims before they show on the skin.

So I designed Fish Doctor around video and memory:

🎯 1. Every fish gets a patient file
A YOLOv8 detector (trained by me, mAP50 0.85) + ByteTrack gives each fish an ID.
Once a fish is checked it gets a ✔ and is not re-checked when it swims back.

↔️ 2. No verdict until both sides are seen
Swim direction tells me which flank faces the camera.
A fish is judged only after enough frames of its LEFT and RIGHT side.

🧠 3. Four engines vote, over time
• a trained YOLOv8 disease model (7 classes)
• a zero-shot CLIP screen: diseases described in words (fin rot, ich, columnaris, popeye…)
• colour rules in HSV space
• 10 behaviour rules from the trajectory: scratching, spinning, bumping (poor vision), gasping, tilting…
A sign must repeat across frames before it counts. One bad frame can't cause an alarm.

🐠 4. It knows what is NORMAL for each species
Black stripes are healthy on an angelfish. A corydoras SHOULD sit on the bottom.
A 36-species profile removes those false alarms and adds ideal temperature and pH.

💊 5. It ends with a care plan, not just a label
Every finding comes with likely causes and numbered steps.

What I learned building it:
1️⃣ Zero-shot models are a great start, but slow and unsure. Training my own small model made it ~5x faster.
2️⃣ I didn't hand-label: a big model (YOLO-World) labelled my frames, a small model learned from it (teacher → student).
3️⃣ Hand-made rules confuse pattern with disease. Domain knowledge (species profiles) fixed more errors than any threshold.
4️⃣ Profile before optimising: one model call per fish, not the detector, was the bottleneck. Batching + smaller crops: 1.5 → 5.3 frames/s on a laptop CPU.
5️⃣ Be honest about limits. My disease model still misses about half the cases. It's a helper, not a vet.

Stack: Python · YOLOv8 · YOLO-World · CLIP · ByteTrack · Kalman filter · OpenCV · Streamlit · Google Colab

Next: a health timeline per fish over days, so the app can say "fish #7 is getting worse".

Feedback from aquarists and CV folks is very welcome 🙏

#ComputerVision #DeepLearning #YOLO #CLIP #MachineLearning #Python #Aquarium #AIForGood

(Photos in the demo: Wikimedia Commons, CC BY-SA 4.0, credited in the video.)
