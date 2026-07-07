RLAIF Flight Booking Agent

This project develops a **task-oriented dialogue agent** for airline ticket recommendation using **Multi-Agent Reinforcement Learning from AI Feedback (RLAIF)**. The system aims to **efficiently ask relevant questions**, satisfy user constraints, and give optimal flight recommendations—all **without human feedback** during training.

---

## Features

- **Multi-Agent Setup**
  - **Booking Agent**: Learns dialogue policies to interact with users
  - **User Simulator**: Provides realistic user goals for self-play
  - **AI Judge**: Evaluates responses and generates reward signals
- **Three-Phase Training Pipeline**
  1. **Supervised Fine-Tuning (SFT)**: Baseline dialogue behavior
  2. **AI Preference Generation & Reward Modeling**
  3. **RL Optimization** (PPO / DPO) using AI feedback
- **Task-Oriented Dialogue**
  - Multi-turn conversation
  - Slot filling (origin, destination, dates, budget, preferences)
  - Goal completion reward
- **Autonomous Data Generation**
  - Self-play dialogues
  - AI preference ranking
  - Fully automated pipeline
  
for fine-tuning:
gcloud builds submit \
  --project rlaif-project \
  --config cloudbuild.yaml \
  --substitutions _IMAGE=gcr.io/rlaif-project/mistral-sft-trainer:v8_3,_DOCKERFILE=Dockerfile.finetune \
  --timeout 30m \
  --machine-type e2-highcpu-8 \
  .

for rlaif pipeline:
gcloud builds submit \
  --project rlaif-project \
  --config cloudbuild.yaml \
  --substitutions _IMAGE=gcr.io/rlaif-project/rlaif-pipeline:v1,_DOCKERFILE=Dockerfile.rlaif \
  --timeout 30m \
  --machine-type e2-highcpu-8 \
  .