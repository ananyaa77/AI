import argparse
from collections import deque

from agent import Agent
from console import PygameApp
from definitions import VECTORS
from utils import load_config


class MyAgent(Agent):

    def __init__(self):
        super(MyAgent, self).__init__()

    def reset(self):
        super(MyAgent, self).reset()

        self.pos = (0, 0)
        self.start = (0, 0)
        self.direction = "E"

        self.visited = set()
        self.safe = {(0, 0)}
        self.walls = set()

        self.has_gold = False
        self.arrow_used = False
        self.wumpus_alive = True

        self.plan = []

    def left_dir(self, direction):
        order = ["N", "W", "S", "E"]
        return order[(order.index(direction) + 1) % 4]

    def right_dir(self, direction):
        order = ["N", "E", "S", "W"]
        return order[(order.index(direction) + 1) % 4]

    def neighbours(self, cell):
        row, col = cell
        result = []

        for dr, dc in VECTORS.values():
            result.append((row + dr, col + dc))

        return result

    def front_cell(self):
        dr, dc = VECTORS[self.direction]
        return (self.pos[0] + dr, self.pos[1] + dc)

    def update_position_from_last_action(self, senses):
        if self.last_action == "LEFT":
            self.direction = self.left_dir(self.direction)

        elif self.last_action == "RIGHT":
            self.direction = self.right_dir(self.direction)

        elif self.last_action == "FORWARD":
            target = self.front_cell()

            if senses["Bump"]:
                self.walls.add(target)
                if target in self.safe:
                    self.safe.remove(target)
            else:
                self.pos = target
                self.safe.add(self.pos)

        elif self.last_action == "GRAB":
            self.has_gold = True

        elif self.last_action == "SHOOT":
            self.arrow_used = True

        if senses["Scream"]:
            self.wumpus_alive = False

    def update_knowledge(self, senses):
        self.visited.add(self.pos)
        self.safe.add(self.pos)

        nearby = self.neighbours(self.pos)

        # No breeze and no stench means every adjacent square is safe.
        if not senses["Breeze"] and not senses["Stench"]:
            for cell in nearby:
                if cell not in self.walls:
                    self.safe.add(cell)

        # If the Wumpus is dead, stench no longer matters.
        elif not senses["Breeze"] and not self.wumpus_alive:
            for cell in nearby:
                if cell not in self.walls:
                    self.safe.add(cell)

    def update(self, senses):
        super(MyAgent, self).update(senses)

        self.update_position_from_last_action(self.last_senses)
        self.update_knowledge(self.last_senses)

    def direction_to(self, start, target):
        sr, sc = start
        tr, tc = target
        diff = (tr - sr, tc - sc)

        for direction, vector in VECTORS.items():
            if vector == diff:
                return direction

        return None

    def bfs_path(self, goal):
        queue = deque()
        queue.append((self.pos, []))

        seen = {self.pos}

        while queue:
            current, path = queue.popleft()

            if current == goal:
                return path

            for nxt in self.neighbours(current):
                if nxt in seen:
                    continue

                if nxt in self.walls:
                    continue

                if nxt not in self.safe:
                    continue

                seen.add(nxt)
                queue.append((nxt, path + [nxt]))

        return None

    def path_to_actions(self, path):
        actions = []

        current_pos = self.pos
        current_dir = self.direction

        for next_pos in path:
            wanted_dir = self.direction_to(current_pos, next_pos)

            while current_dir != wanted_dir:
                current_dir = self.right_dir(current_dir)
                actions.append("RIGHT")

            actions.append("FORWARD")
            current_pos = next_pos

        return actions

    def find_safe_unvisited_path(self):
        best_path = None

        for cell in self.safe:
            if cell in self.visited:
                continue

            if cell in self.walls:
                continue

            path = self.bfs_path(cell)

            if path is None:
                continue

            if best_path is None or len(path) < len(best_path):
                best_path = path

        return best_path

    def route_home(self):
        return self.bfs_path(self.start)

    def act(self):
        senses = self.last_senses

        if senses is None:
            return self.remember_action("NO_ACTION")

        if senses["Glimmer"] and not self.has_gold:
            return self.remember_action("GRAB")

        if self.has_gold and self.pos == self.start:
            return self.remember_action("EXIT")

        if self.plan:
            return self.remember_action(self.plan.pop(0))

        if self.has_gold:
            path = self.route_home()

            if path is not None:
                self.plan = self.path_to_actions(path)

                if self.plan:
                    return self.remember_action(self.plan.pop(0))

            return self.remember_action("EXIT")

        path = self.find_safe_unvisited_path()

        if path is not None:
            self.plan = self.path_to_actions(path)

            if self.plan:
                return self.remember_action(self.plan.pop(0))

        # No safe unexplored square left, so return home and exit.
        path = self.route_home()

        if path is not None:
            self.plan = self.path_to_actions(path)

            if self.plan:
                return self.remember_action(self.plan.pop(0))

        return self.remember_action("NO_ACTION")


def parse_args():
    """Read command-line options for launching the logic-agent emulator."""
    parser = argparse.ArgumentParser(description="Run Wumpus World with the logic agent.")
    parser.add_argument("--config", default="game_config.yaml", help="YAML config file for game parameters.")
    parser.add_argument("--cave", default="empty", help="Named cave profile from the YAML config.")
    parser.add_argument("--show-window", default="true", help="Override emulator.show_window from the config.")
    parser.add_argument("--seed", help="Override cave.seed from the config with an integer.")
    return parser.parse_args()


def main():
    """Create a MyAgent and launch the pygame emulator in auto-play mode."""
    args = parse_args()

    agent = MyAgent()
    config = load_config(args.config, cave_name=args.cave, show_window=args.show_window, seed=args.seed)
    PygameApp(agent=agent, config=config).run()


if __name__ == "__main__":
    main()




