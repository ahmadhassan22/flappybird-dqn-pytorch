# Flappy Bird RL Agent - Deep Q-Network (DQN) with PyTorch

## Overview
This project implements a Deep Q-Network (DQN) agent from scratch to autonomously play Flappy Bird. Rather than following a tutorial end-to-end, this project involved identifying bugs in a broken codebase, diagnosing training failures, and systematically resolving 7+ critical issues to get a working RL pipeline -- ultimately training an agent over 326,000 episodes to successfully navigate pipes.

## Problem Statement
Reinforcement Learning implementations are notoriously difficult to debug -- silent failures, wrong tensor shapes, mismatched variable names, and incorrect network updates can all cause training to silently fail or converge to suboptimal policies. This project required deep understanding of the DQN algorithm to identify what was broken and why.

## What Makes This Different from a Tutorial
- Started with a broken codebase with 7+ bugs across multiple files
- Diagnosed and fixed issues including: missing nn.Module inheritance, incorrect state_dict vs load_state_dict calls, variable name mismatches, missing hyperparameter loading, wrong tensor unpacking, and numpy/tensor type mismatches
- Made environment setup decisions independently (CUDA vs CPU, conda environment management)
- Monitored training behavior over 300k+ episodes and made informed decisions about when to stop
- Understood reward curves and epsilon decay to evaluate training progress

## Architecture
- Policy Network: DQN that selects actions based on current state
- Target Network: Periodically synced copy of policy network for stable Q-value targets
- Experience Replay Memory: FIFO buffer storing (state, action, next_state, reward, done) tuples
- Epsilon-Greedy Exploration: Decays from 1.0 to 0.05 over training

## Key Features
- Configurable hyperparameters via parameters.yaml
- Auto-saves best model checkpoint during training
- Logs best rewards to file for training analysis
- Supports both training mode and visual inference mode
- CUDA/MPS/CPU device auto-detection

## Tech Stack
- PyTorch: Neural network, GPU training
- Gymnasium: RL environment interface
- Flappy Bird Gymnasium: Game environment
- YAML: Hyperparameter configuration
- Python 3.11: Core language

## Project Structure
agent.py              - Main DQN agent, training and inference loop
dqn.py                - Neural network architecture
experience_replay.py  - Replay memory buffer
parameters.yaml       - Hyperparameter configuration
runs/                 - Saved models and training logs

## Hyperparameters
epsilion_init: 1
epsilon_min: 0.05
epsilon_decay: 0.9995
replay_memory_size: 100000
mini_batch_size: 32
network_sync_rate: 10
alpha: 0.001
gamma: 0.99
reward_threshold: 1000

## How to Run

### 1. Setup Environment
conda create -n flappy_rl python=3.11
conda activate flappy_rl
pip install -r requirements.txt

### 2. Train
python agent.py flappybirdv0 --train

### 3. Watch Trained Agent Play
python agent.py flappybirdv0

## Training Results
- Trained for 326,000+ episodes over 8-10 hours on NVIDIA RTX 2050
- Reward improved from -7.5 (random) to consistently +5 to +6 (passing multiple pipes)
- Epsilon decayed from 1.0 to 0.05 confirming full exploration-to-exploitation transition

## Skills Demonstrated
- Deep Q-Network implementation from scratch
- Debugging complex RL training pipelines
- PyTorch model management (saving, loading, device handling)
- GPU training with CUDA
- Hyperparameter configuration and training monitoring
- Conda environment and dependency management
