import numpy as np

# -------------------------------
# Objective function (to minimize)
# Example: Sphere function
# -------------------------------
def objective_function(x):
    return np.sum(x ** 2)

# -------------------------------
# TLBO Algorithm
# -------------------------------
def tlbo(pop_size, dimensions, bounds, max_iter):
    # Initialize learners randomly
    population = np.random.uniform(bounds[0], bounds[1],
                                   (pop_size, dimensions))

    # Evaluate initial population
    fitness = np.array([objective_function(ind) for ind in population])

    for iteration in range(max_iter):

        # ===============================
        # Teacher Phase
        # ===============================
        teacher_index = np.argmin(fitness)
        teacher = population[teacher_index]

        mean_population = np.mean(population, axis=0)
        teaching_factor = np.random.randint(1, 3)  # 1 or 2

        new_population = population + np.random.rand() * \
                         (teacher - teaching_factor * mean_population)

        # Evaluate new population
        new_fitness = np.array([objective_function(ind)
                                for ind in new_population])

        # Accept better solutions
        for i in range(pop_size):
            if new_fitness[i] < fitness[i]:
                population[i] = new_population[i]
                fitness[i] = new_fitness[i]

        # ===============================
        # Learner Phase
        # ===============================
        for i in range(pop_size):
            j = np.random.randint(pop_size)
            while j == i:
                j = np.random.randint(pop_size)

            if fitness[i] < fitness[j]:
                candidate = population[j] + np.random.rand() * \
                            (population[i] - population[j])
            else:
                candidate = population[i] + np.random.rand() * \
                            (population[j] - population[i])

            candidate_fitness = objective_function(candidate)

            if candidate_fitness < fitness[i]:
                population[i] = candidate
                fitness[i] = candidate_fitness

        # Print progress
        print(f"Iteration {iteration + 1}: Best Fitness = {np.min(fitness)}")

    best_index = np.argmin(fitness)
    return population[best_index], fitness[best_index]


# -------------------------------
# Run TLBO
# -------------------------------
if __name__ == "__main__":
    best_solution, best_value = tlbo(
        pop_size=30,
        dimensions=5,
        bounds=(-10, 10),
        max_iter=50
    )

    print("\nBest Solution:", best_solution)
    print("Best Objective Value:", best_value)
