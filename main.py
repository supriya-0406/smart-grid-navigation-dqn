import numpy as np
import random
from collections import deque

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# Environment settings
state_size = 5
action_size = 5

# DQN parameters
gamma = 0.95
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
learning_rate = 0.001

memory = deque(maxlen=2000)

# Build Neural Network
model = Sequential([
    Dense(24, input_dim=state_size, activation='relu'),
    Dense(24, activation='relu'),
    Dense(action_size, activation='linear')
])

model.compile(loss='mse', optimizer=Adam(learning_rate=learning_rate))

# Reward matrix
rewards = np.array([
    [-1, -1, -1, -1, 100],
    [-1, -100, -1, -100, -1],
    [-1, -1, -1, -1, -1],
    [-100, -1, -100, -1, -1],
    [-1, -1, -1, -1, -1]
])

# Training
episodes = 100

for e in range(episodes):

    state = np.random.randint(0, 5)
    state_vector = np.zeros((1, state_size))
    state_vector[0][state] = 1

    while state != 4:

        # Exploration vs exploitation
        if np.random.rand() <= epsilon:
            action = random.randrange(action_size)
        else:
            q_values = model.predict(state_vector, verbose=0)
            action = np.argmax(q_values[0])

        reward = rewards[state][action]

        next_state = action
        next_state_vector = np.zeros((1, state_size))
        next_state_vector[0][next_state] = 1

        done = next_state == 4

        memory.append((state_vector, action, reward, next_state_vector, done))

        state = next_state
        state_vector = next_state_vector

        # Training from memory
        if len(memory) > 32:

            minibatch = random.sample(memory, 32)

            for s, a, r, ns, d in minibatch:

                target = r

                if not d:
                    target = r + gamma * np.amax(model.predict(ns, verbose=0)[0])

                target_f = model.predict(s, verbose=0)
                target_f[0][a] = target

                model.fit(s, target_f, epochs=1, verbose=0)

    # Reduce exploration
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay

print("\nTraining Complete")

# Test
state = 0
path = [state]

while state != 4:

    state_vector = np.zeros((1, state_size))
    state_vector[0][state] = 1

    action = np.argmax(model.predict(state_vector, verbose=0)[0])

    path.append(action)
    state = action

print("\nOptimal Path:")
print(path)
