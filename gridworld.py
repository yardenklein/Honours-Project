import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame
import sys
from gymnasium.envs.registration import register

class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self, render_mode=None, size=5):
        self.size = size  # The size of the square grid
        self.window_size = 512  # The size of the PyGame window

        # Observations are the agent's position encoded as (row, column)
        self.observation_space = spaces.Box(0, size - 1, shape=(2,), dtype=int)

        # Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        self.action_space = spaces.Discrete(4)

        # Rendering attributes
        self.render_mode = render_mode
        self.window = None
        self.clock = None

        # Position attributes
        self._agent_location = None
        self._target_location = None

        # Obstacle positions
        self._obstacle_locations = []

    def _get_obs(self):
        # Need to update this to include obstacles, agent pos and target
        #return self._agent_location

        return {
        "agent": tuple(self._agent_location),
        "goal": tuple(self._target_location),
        "obstacles": [tuple(obs) for obs in self._obstacle_locations]
    }

    def _get_info(self):
        return {"distance": np.linalg.norm(self._agent_location - self._target_location, ord=1)}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Start in top-left corner
        self._agent_location = np.array([0, 0], dtype=int)

        # Goal in bottom-right
        self._target_location = np.array([self.size - 1, self.size - 1], dtype=int)

         # Add obstacles (two fixed obstacles) - do this for testing then add randomized
        self._obstacle_locations = [

            np.array([2, 2]),  
            #np.array([3, 1]),  
            np.array([0, 5]),
            #np.array([4, 3]),
            np.array([4, 4]),
            #np.array([4, 1]),
            #np.array([3, 3])
        
        ]  

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    # def step(self, action):
    #     # Map action to movement
    #     move = {
    #         0: np.array([-1, 0]),  # UP
    #         1: np.array([0, 1]),   # RIGHT
    #         2: np.array([1, 0]),   # DOWN
    #         3: np.array([0, -1])   # LEFT
    #     }[action]

    #     proposed_location = np.clip(self._agent_location + move, 0, self.size - 1)

    #     # Check for obstacle
    #     if any(np.array_equal(proposed_location, obs) for obs in self._obstacle_locations):
    #         reward = -5  # Penalty for hitting obstacle
    #         # Agent does not move
    #     else:
    #         self._agent_location = proposed_location
    #         reward = 10.0 if np.array_equal(self._agent_location, self._target_location) else -1

    #     terminated = np.array_equal(self._agent_location, self._target_location)
    #     observation = self._get_obs()
    #     info = self._get_info()

    #     # Move agent (with clipping to grid bounds)
    #     # self._agent_location = np.clip(self._agent_location + move, 0, self.size - 1)

    #     # terminated = np.array_equal(self._agent_location, self._target_location)
    #     # reward = 10.0 if terminated else -1
    #     # observation = self._get_obs()
    #     # info = self._get_info()



    #     if self.render_mode == "human":
    #         self._render_frame()

    #     return observation, reward, terminated, False, info

    # New step function with reward shaping

    def step(self, action):
        # Map action to movement
        move = {
            0: np.array([-1, 0]),  # UP
            1: np.array([0, 1]),   # RIGHT
            2: np.array([1, 0]),   # DOWN
            3: np.array([0, -1])   # LEFT
        }[action]

        old_dist = np.abs(self._agent_location - self._target_location).sum()
        proposed_location = np.clip(self._agent_location + move, 0, self.size - 1)

        # Check for obstacle
        if any(np.array_equal(proposed_location, obs) for obs in self._obstacle_locations):
            reward = -5  # Penalty for hitting obstacle
            new_dist = old_dist
        else:
            self._agent_location = proposed_location
            new_dist = np.abs(self._agent_location - self._target_location).sum()
            reward = 10.0 if np.array_equal(self._agent_location, self._target_location) else -1

        # Reward shaping: small bonus for moving closer to the goal
        if new_dist < old_dist:
            reward += 1
        elif new_dist > old_dist:
            reward -= 1

        terminated = np.array_equal(self._agent_location, self._target_location)
        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, False, info

    def render(self, mode=None):
        if mode == "rgb_array":
            return self._render_rgb_array()
        elif self.render_mode == "human":
            self._render_frame()

    def _render_frame(self):
        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None:
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))

        pix_square_size = self.window_size // self.size

        # Draw target
        pygame.draw.rect(
            canvas,
            (0, 255, 0),
            pygame.Rect(
                self._target_location[1] * pix_square_size,
                self._target_location[0] * pix_square_size,
                pix_square_size,
                pix_square_size,
            ),
        )

        # Draw Obstacles
        for obs in self._obstacle_locations:
            pygame.draw.rect(
                canvas,
                (255, 0, 0),
                pygame.Rect(
                    obs[1] * pix_square_size,
                    obs[0] * pix_square_size,
                    pix_square_size,
                    pix_square_size,
                ),
            )

        # Draw agent
        pygame.draw.circle(
            canvas,
            (0, 0, 255),
            (self._agent_location[1] * pix_square_size + pix_square_size // 2,
             self._agent_location[0] * pix_square_size + pix_square_size // 2),
            pix_square_size // 3,
        )

        # Draw grid lines
        for x in range(self.size):
            pygame.draw.line(canvas, (0, 0, 0), (0, x * pix_square_size), (self.window_size, x * pix_square_size))
            pygame.draw.line(canvas, (0, 0, 0), (x * pix_square_size, 0), (x * pix_square_size, self.window_size))

        font = pygame.font.SysFont(None, 36)
        episode_num = getattr(self, "episode_number", None)
        if episode_num is not None:
            text = font.render(f"Episode: {episode_num}", True, (0, 0, 0))
            canvas.blit(text, (10, 10))

        self.window.blit(canvas, canvas.get_rect())
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

    def _render_rgb_array(self):

        if not pygame.get_init():
            pygame.init()
        if not pygame.font.get_init():
            pygame.font.init()
            
        surface = pygame.Surface((self.window_size, self.window_size))
        surface.fill((255, 255, 255))

        pix_square_size = self.window_size // self.size

        # Draw target
        pygame.draw.rect(
            surface,
            (0, 255, 0),
            pygame.Rect(
                self._target_location[1] * pix_square_size,
                self._target_location[0] * pix_square_size,
                pix_square_size,
                pix_square_size,
            ),
        )

        # Draw obstacles
        for obs in self._obstacle_locations:
            pygame.draw.rect(
                surface,
                (255, 0, 0),
                pygame.Rect(
                    obs[1] * pix_square_size,
                    obs[0] * pix_square_size,
                    pix_square_size,
                    pix_square_size,
                ),
            )

        # Draw agent
        pygame.draw.circle(
            surface,
            (0, 0, 255),
            (self._agent_location[1] * pix_square_size + pix_square_size // 2,
            self._agent_location[0] * pix_square_size + pix_square_size // 2),
            pix_square_size // 3,
        )

        # Draw grid lines
        for x in range(self.size):
            pygame.draw.line(surface, (0, 0, 0), (0, x * pix_square_size), (self.window_size, x * pix_square_size))
            pygame.draw.line(surface, (0, 0, 0), (x * pix_square_size, 0), (x * pix_square_size, self.window_size))

        # Draw episode number
        font = pygame.font.SysFont(None, 36)
        episode_num = getattr(self, "episode_number", None)
        if episode_num is not None:
            text = font.render(f"Episode: {episode_num}", True, (0, 0, 0))
            surface.blit(text, (10, 10))

        # Convert surface to numpy RGB array
        return pygame.surfarray.array3d(surface).swapaxes(0, 1)


if __name__ == "__main__":
    env = GridWorldEnv(render_mode="human", size=10)
    obs, info = env.reset()

    done = False
    while not done:
        action = env.action_space.sample()  # Random policy
        obs, reward, done, _, info = env.step(action)
        print(f"Obs: {obs}, Reward: {reward}, Info: {info}")

    env.close()