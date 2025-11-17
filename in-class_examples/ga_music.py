import random

class GAMelodyMaker:
    def __init__(self, population_size, melody_length, generations, mutation_rate):
        self.population_size = population_size
        self.melody_length = melody_length
        self.generations = generations
        self.mutation_rate = mutation_rate

        # C major scale MIDI notes (C4 to C5)
        self.c_major = [60, 62, 64, 65, 67, 69, 71, 72]
        self.all_notes = list(range(60, 73))  # All chromatic notes from C4 to C5

    # generate a random melody in the octave
    def generate_random_melody(self):
        return [random.choice(self.all_notes) for _ in range(self.melody_length)]

    # compute fitness for a melody
    # idea: count the number of notes in the melody that are in the key of C major
    def fitness(self, melody):
        score = 0
        for i, note in enumerate(melody):
            if note in self.c_major:
                score += 1
        return score

    # single-point crossover        
    def crossover(self, parent1, parent2):
        point = random.randint(1, self.melody_length-1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2

    # randomly mutate notes
    def mutate(self, melody):
        return [random.choice(self.all_notes) if random.random() < self.mutation_rate else n for n in melody]

    # run the genetic algorithm to generate a melody
    def run_ga(self):
        # initialize the initial population
        population = [self.generate_random_melody() for _ in range(self.population_size)]

        # for each generation
        for generation in range(self.generations):
            # evaluate fitness
            scores = [self.fitness(m) for m in population]
            population = [m for _, m in sorted(zip(scores, population), reverse=True)]

            # print best fitness occasionally
            best_score = self.fitness(population[0])
            if generation % 10 == 0:
                print(f"Generation {generation}: Best fitness = {best_score}")

            # selection (top 50%)
            selected = population[:self.population_size//2]

            # crossover & mutation to refill population
            children = []
            while len(children) < self.population_size - len(selected):
                p1, p2 = random.sample(selected, 2)
                c1, c2 = self.crossover(p1, p2)
                children.append(self.mutate(c1))
                if len(children) < self.population_size - len(selected):
                    children.append(self.mutate(c2))

            population = selected + children

        return population[0]
    
