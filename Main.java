package Algos.Lab5;

import Algos.Lab5.core.Maze;
import Algos.Lab5.core.MazeGenerator;
import Algos.Lab5.graph.BfsResult;
import Algos.Lab5.graph.BreadthFirstSearch;
import Algos.Lab5.graph.MazeGraphAdapter;
import Algos.Lab5.planning.QLearningAgent;
import Algos.Lab5.planning.QLearningResult;
import Algos.Lab5.planning.ValueIteration;
import Algos.Lab5.planning.ValueIterationResult;

import java.util.Locale;

public class Main {
    public static void main(String[] args) {
        int[] rows = {5, 8, 10, 10, 12};
        int[] cols = {5, 8, 10, 10, 12};
        long[] seeds = {42L, 101L, 777L, 1234L, 2025L};

        int episodes = 2000;
        int maxStepsPerEpisode = 300;

        System.out.println("Сравнение BFS, Value Iteration и Q-learning на лабиринтах с разными seed");
        System.out.println("Параметры Q-learning: episodes=" + episodes + ", maxSteps=" + maxStepsPerEpisode
                + ", alpha=0.5, gamma=0.95, epsilon: 1.0 -> 0.05 (decay=0.995)");
        System.out.println();

        for (int i = 0; i < seeds.length; i++) {
            int r = rows[i];
            int c = cols[i];
            long seed = seeds[i];

            Maze maze = MazeGenerator.generate(r, c, seed);
            MazeGraphAdapter mazeGraph = new MazeGraphAdapter(maze);
            int startId = mazeGraph.idOf(maze.start());
            int goalId = mazeGraph.idOf(maze.goal());

            BfsResult bfs = BreadthFirstSearch.findPath(mazeGraph.graph(), startId, goalId);
            ValueIterationResult vi = new ValueIteration(maze, 0.95, 1e-6, 10_000).solve();

            QLearningAgent agent = new QLearningAgent(
                    maze, maze.states(), maze.start(),
                    0.5, 0.95, 1.0, 0.995, 0.05, seed);
            QLearningResult ql = agent.train(episodes, maxStepsPerEpisode);

            double successRate = 100.0 * ql.successfulEpisodes() / ql.episodes();

            System.out.println("=== Лабиринт " + r + "x" + c + " (seed=" + seed + ", вершин=" + mazeGraph.graph().vertexCount() + ") ===");
            System.out.println("BFS:             длина пути = " + bfs.pathLength()
                    + ", извлечено вершин = " + bfs.visitedVertices()
                    + ", шагов обучения = 0");
            System.out.println("Value Iteration: длина пути = " + vi.pathLength()
                    + ", проходов = " + vi.sweeps()
                    + ", обновлений = " + vi.updates()
                    + ", сходимость = " + vi.converged());
            System.out.println(String.format(Locale.ROOT,
                    "Q-learning:      длина пути = %d, шагов обучения = %d, успешных эпизодов = %d/%d (%.1f%%)",
                    ql.pathLength(), ql.totalSteps(), ql.successfulEpisodes(), ql.episodes(), successRate));
            System.out.println();
        }
    }
}
