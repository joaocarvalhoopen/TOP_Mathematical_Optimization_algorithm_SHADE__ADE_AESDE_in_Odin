/*

The SHADE optimizer (Success-History based Adaptive Differential Evolution) is a
powerful algorithm for finding the best solution to a complex mathematical problem.
It's a highly effective member of the "Differential Evolution" family of optimizers.

Think of it like a team of hikers trying to find the lowest point in a huge, foggy
mountain range. Instead of all following the same rules, each hiker learns from their
past successes and the successes of others to decide how big their next step should
be and in what direction.

## How It Works

SHADE's effectiveness comes from three key ideas:

1. Success-History Adaptation

This is the core concept. The algorithm has to choose two crucial parameters for each
"step" (or generation):

    Scaling Factor (F): Controls how big a jump a solution takes.

    Crossover Rate (CR): Controls how much a new potential solution borrows from an old one.

Instead of using fixed values, SHADE maintains a historical memory of F and CR values that
have previously led to successful moves (i.e., found a better solution). When creating new
solutions, it randomly picks from this memory of "good" parameters and slightly adjusts them.
This allows the algorithm to automatically adapt to the problem's landscape, using larger steps
when exploring and smaller, more precise steps when closing in on a solution.

2. External Archive

SHADE keeps an "archive" of solutions that were recently replaced by better ones. When creating
new trial solutions, it can borrow information not just from the current population but also
from these recently discarded individuals.

This has a huge benefit: it increases diversity. By considering older solutions, the algorithm is
less likely to have its entire population converge on a single peak too early. This helps it escape
local optima (small valleys) and find the true global optimum (the lowest point in the entire range).

3. "current-to-pbest/1" Mutation Strategy

This is the specific formula SHADE uses to create new potential solutions (called "mutant vectors").
It works by taking one of the percentile-best solutions found so far and using it as a target direction.
This strategy effectively balances greed (moving towards a known good area) with exploration (using
differences between other random solutions to jump around).

In summary, SHADE is a smart optimizer because it learns from its own experience. By constantly adapting
its strategy based on what has worked in the past and using an archive to avoid getting stuck, it can
efficiently navigate very complex problems to find high-quality solutions.

*/


package shade_ade_aesde_single_thread

import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:slice"
import "core:os"

// xoshiro

// 1. Problem and Algorithm Constants

DIMENSION :: 10
// DIMENSION :: 50
// DIMENSION :: 100
// DIMENSION :: 200
// DIMENSION :: 300
// DIMENSION :: 500
// DIMENSION :: 600

POP_SIZE ::  18 * DIMENSION

MAX_EVALS ::   20000 * DIMENSION       // DIMENSION 10
// MAX_EVALS ::   80000 * DIMENSION      // DIMENSION 50
// MAX_EVALS ::  200000 * DIMENSION      // DIMENSION 100
// MAX_EVALS ::  400000 * DIMENSION      // DIMENSION 200
// MAX_EVALS ::  650000 * DIMENSION      // DIMENSION 300
// MAX_EVALS :: 1200000 * DIMENSION      // DIMENSION 500
// MAX_EVALS :: 1500000 * DIMENSION      // DIMENSION 600


// BOUND_MIN :: -30.0
// BOUND_MAX :: 30.0

BOUND_MIN :: -5.0
BOUND_MAX :: 5.0


MEMORY_SIZE :: 100
P_BEST_RATE :: 0.11
ARCHIVE_SIZE_FACTOR :: 2.5
ARCHIVE_MAX_SIZE :: int( ARCHIVE_SIZE_FACTOR * POP_SIZE )

// LOG_INTERVAL :: 25
LOG_INTERVAL :: 500


// 2. High-Quality 64-bit Random Number Generator (xoshiro256**)
// State of the generator. Must be seeded non-zero.
s : [ 4 ]u64

// Helper function for 64-bit left rotation
rotl :: #force_inline proc ( x : u64, k : int ) -> u64 {

    return ( x << uint( k ) ) | ( x >> ( 64 - uint( k ) ) )
}

// The xoshiro256** generator. Returns a 64-bit random number.
// This is a state-of-the-art generator, very fast and with excellent statistical properties.
next_rand64 :: proc ( ) -> u64 {
    
    result : u64 = rotl( s[ 1 ] * 5, 7 ) * 9
    t : u64 = s[ 1 ] << 17

    s[ 2 ] ~= s[ 0 ]
    s[ 3 ] ~= s[ 1 ]
    s[ 1 ] ~= s[ 2 ]
    s[ 0 ] ~= s[ 3 ]
    s[ 2 ] ~= t
    s[ 3 ] = rotl( s[ 3 ], 45 )

    return result
}

// Seeding mechanism using splitmix64 to initialize the 256-bit state.
seed_rng :: proc ( seed_value : u64 ) {
    
    seed_value := seed_value
    
    // Ensure seed is not 0
    if seed_value == 0 {
        
        // seed_value = (uint64_t)time(NULL);
        seed_value = rand.uint64( )
    }
    state : u64 = seed_value
    for i : int = 0; i < 4; i += 1 {
        
        state += 0x9e3779b97f4a7c15
        z : u64 = state
        z = ( z ~ ( z >> 30 ) ) * 0xbf58476d1ce4e5b9
        z = ( z ~ ( z >> 27 ) ) * 0x94d049bb133111eb
        s[ i ] = z ~ ( z >> 31 )
    }
}

// Generates a random double in [0.0, 1.0) with high precision.
// This uses the 53 high bits of the 64-bit integer, matching double's mantissa.
rand_01 :: proc ( ) -> f64 {

    return ( f64( next_rand64( ) >> 11 ) ) * ( 1.0 / f64( 9007199254740992.0 ) ) // 1.0 / 2^53
}

// Generates a random double between min and max
rand_double :: proc ( min : f64, max : f64 ) -> f64 {
    
    return min + rand_01( ) * ( max - min )
}

// Generates a random integer between min and max (inclusive)
rand_int :: proc ( min : int, max : int ) -> int {
    
    return min + int( next_rand64( ) % u64( max - min + 1 ) )
}

// Box-Muller transform using our better RNG
normal_dist :: proc ( mu : f64, sigma : f64 ) -> f64 {
    
    u1, u2 : f64
    // Ensure u1 is not zero to avoid log(0)
    for {
        
        u1 = rand_01( )
        if u1 != 0.0 {
            
            break
        }
    }
    u2 = rand_01( )
    z : f64 = math.sqrt( -2.0 * math.log( u1, math.E )) * math.cos( 2.0 * math.PI * u2 )
    return mu + sigma * z
}

// Inverse transform sampling for Cauchy using our better RNG
cauchy_dist :: proc ( mu : f64, gamma : f64 ) -> f64 {
    
    p : f64
    // Avoid p=0.5 which would result in tan(0) and p=0 or p=1 which are infinities
    for {
        p = rand_01( )
        
        if p != 0.0 && p != 0.5 && p != 1.0 {
            
            break
        }
    } 
    // while (p == 0.0 || p == 0.5 || p == 1.0);
    return mu + gamma * math.tan( math.PI * ( p - 0.5 ) )
}

// 3. Objective and Sorting Helper

rosenbrock :: proc ( x : [ ] f64 ) -> f64 {

    sum : f64 = 0.0
    for i : int = 0; i < DIMENSION - 1; i += 1 {
        
        term1 : f64 = x[ i + 1 ] - x[ i ] * x[ i ]
        term2 : f64 = 1.0 - x[ i ]
        sum += 100.0 * term1 * term1 + term2 * term2
    }
    return sum
}

/*

double* fitness_for_qsort;

int compare_indices(const void *a, const void *b) {
    int idx_a = *(const int *)a;
    int idx_b = *(const int *)b;
    if (fitness_for_qsort[idx_a] < fitness_for_qsort[idx_b]) return -1;
    if (fitness_for_qsort[idx_a] > fitness_for_qsort[idx_b]) return 1;
    return 0;
}

*/

fitness_for_qsort : [ ]f64

compare_indices :: proc ( a : int, b : int ) -> bool {
    idx_a : int = a
    idx_b : int = b
    if fitness_for_qsort[ idx_a ] < fitness_for_qsort[ idx_b ] {
       
       return true
    }
    if fitness_for_qsort[ idx_a ] > fitness_for_qsort[ idx_b ] {
       
       return false
    }
    return false
}



// 4. SHADE Optimizer 
shade_optimizer :: proc ( best_solution_out : [ ]f64 ) -> f64 {

    // This function remains exactly the same as the previous corrected version,
    // as it just calls the random number helper functions.
/*
    double (*population)[DIMENSION] = malloc(POP_SIZE * sizeof(*population));
    double *fitness = malloc(POP_SIZE * sizeof(double));
    double (*next_population)[DIMENSION] = malloc(POP_SIZE * sizeof(*next_population));
    double *next_fitness = malloc(POP_SIZE * sizeof(double));
    double (*archive)[DIMENSION] = malloc(ARCHIVE_MAX_SIZE * sizeof(*archive));
*/
    
    population      : [ ][ DIMENSION ]f64 = make( [ ][ DIMENSION ]f64, POP_SIZE )
    fitness         : [ ]f64 = make( [ ]f64, POP_SIZE )
    next_population : [ ][ DIMENSION ]f64 = make( [ ][ DIMENSION ]f64, POP_SIZE )
    next_fitness    : [ ]f64 = make( [ ]f64, POP_SIZE )
    archive         : [ ][ DIMENSION ]f64 = make( [ ][ DIMENSION ]f64, ARCHIVE_MAX_SIZE )
    
    if population == nil || fitness == nil || next_population == nil || next_fitness == nil || archive == nil {
        
        fmt.printfln("ERROR : in shade_optimizer, memory allocation failed!" )
        os.exit( -1 )
    }

    memory_F  : [ MEMORY_SIZE ]f64
    memory_CR : [ MEMORY_SIZE ]f64
    memory_pos    : int = 0
    archive_count : int = 0
    evals         : int = 0
    generation    : int = 0

    // Initialization
    for i : int = 0; i < POP_SIZE; i += 1 {
        
        for j : int = 0; j < DIMENSION; j += 1 {
            
            population[ i ][ j ] = rand_double( BOUND_MIN, BOUND_MAX )
        }
        fitness[ i ] = rosenbrock( population[ i ][ : ] )
    }
    evals = POP_SIZE

    for i : int = 0; i < MEMORY_SIZE; i += 1 {
        
        memory_F[ i ] = 0.5
        memory_CR[ i ] = 0.5
    }

    // Main Optimization Loop
    for evals < MAX_EVALS {
        
        generation += 1

        /*
        double* successful_F = malloc(POP_SIZE * sizeof(double));
        double* successful_CR = malloc(POP_SIZE * sizeof(double));
        double* fitness_improvements = malloc(POP_SIZE * sizeof(double));
        */
        
        successful_F : [ ]f64 = make( [ ]f64, POP_SIZE )
        successful_CR : [ ]f64 = make( [ ]f64, POP_SIZE )
        fitness_improvements : [ ]f64 = make( [ ]f64, POP_SIZE )
        
        success_count : int = 0

        /*
        int* sorted_indices = malloc(POP_SIZE * sizeof(int));
        */
        
        sorted_indices : [ ]int = make( [ ]int, POP_SIZE )
        
        for i : int = 0; i < POP_SIZE; i += 1 {
       
            sorted_indices[ i ] = i
        }
        
        fitness_for_qsort = fitness
        // qsort(sorted_indices, POP_SIZE, sizeof(int), compare_indices);
        slice.sort_by( sorted_indices, compare_indices )

        for i : int = 0; i < POP_SIZE; i += 1 {
            
            mem_idx : int = rand_int( 0, MEMORY_SIZE - 1 )
            mu_cr   : f64 = memory_CR[ mem_idx ]
            cr      : f64 = min( 1.0, max( 0.0, normal_dist( mu_cr, 0.1 ) ) )

            mu_f : f64 = memory_F[ mem_idx ]
            f    : f64 = -1.0
            for f <= 0 {
            
                f = cauchy_dist( mu_f, 0.1 )
            }
            f = min( 1.0, f )

            p_best_idx_max : int = max( 2, int( math.round_f64( P_BEST_RATE * POP_SIZE ) ) )
            p_best_idx : int = sorted_indices[ rand_int( 0, p_best_idx_max - 1 ) ]

            r1 : int
            for { 
                
                r1 = rand_int( 0, POP_SIZE - 1 )
           
                if r1 != i {
                    
                    break
                }
            } // while (r1 == i);

            r2 : int;
            total_pool_size : int = POP_SIZE + archive_count
            for {
               
               r2 = rand_int( 0, total_pool_size - 1 )
               
               if r2 != i && r2 != r1 {
                   
                   break
               }
            } // while (r2 == i || r2 == r1);

            mutant : [ DIMENSION ]f64
            for j : int = 0; j < DIMENSION; j += 1 {
            
                x_r2_j : f64 = ( r2 < POP_SIZE ) ? population[ r2 ][ j ] : archive[ r2 - POP_SIZE ][ j ]
                mutant[ j ] = population[ i ][ j ] + f * ( population[ p_best_idx ][ j ] - population[ i ][ j ]) + f * ( population[ r1 ][ j ] - x_r2_j )
            }

            trial : [ DIMENSION ]f64
            j_rand : int = rand_int( 0, DIMENSION - 1 )
            for j : int = 0; j < DIMENSION; j += 1 {
                
                if rand_01( ) < cr || j == j_rand {
                    
                    trial[ j ] = mutant[ j ]
                } else {
                    
                    trial[ j ] = population[ i ][ j ]
                }
                
                trial[ j ] = min( BOUND_MAX, max( BOUND_MIN, trial[ j ] ) )
            }

            trial_fitness : f64 = rosenbrock( trial[ : ] )
            evals += 1

            if trial_fitness <= fitness[ i ] {
                
                // memcpy(next_population[i], trial, DIMENSION * sizeof(double));
                copy_slice( next_population[ i ][ : ], trial[ 0 : DIMENSION ] )
                
                next_fitness[ i ] = trial_fitness
                if trial_fitness < fitness[ i ] {
                    
                    if archive_count < ARCHIVE_MAX_SIZE {
                        
                        // memcpy(archive[archive_count++], population[i], DIMENSION * sizeof(double));
                        archive_count += 1
                        
                        // copy_slice( archive[ archive_count ][ : ], population[ i ][ : DIMENSION ] )
                        
                        //for i : int = 0; i < POP_SIZE; i += 1 {
                            
                            for j : int = 0; j < DIMENSION; j += 1 {
                                
                                archive[ i ][ j ] = population[ i ][ j ]
                            }
                        //}
                        
                    }
                    
                    successful_F[ success_count ] = f
                    successful_CR[ success_count ] = cr
                    fitness_improvements[ success_count ] = fitness[ i ] - trial_fitness
                    success_count += 1
                }
                
            } else {
                
                // memcpy(next_population[i], population[i], DIMENSION * sizeof(double));
                copy_slice( next_population[ i ][ : ], population[ i ][ : DIMENSION ] )
                next_fitness[ i ] = fitness[ i ]
            }
        }

        /*
        memcpy(population, next_population, POP_SIZE * DIMENSION * sizeof(double));
        memcpy(fitness, next_fitness, POP_SIZE * sizeof(double));
        */
        
        // copy_slice( population, next_population[ : POP_SIZE * DIMENSION ] )
        
                
        for i : int = 0; i < POP_SIZE; i += 1 {
            
            for j : int = 0; j < DIMENSION; j += 1 {
                
                population[ i ][ j ] = next_population[ i ][ j ]
            }
        }
        

        
        copy_slice( fitness, next_fitness[ : POP_SIZE ] )
        
        
        if archive_count > ARCHIVE_MAX_SIZE {
        
            to_remove : int = archive_count - ARCHIVE_MAX_SIZE
            for k : int = 0; k < to_remove; k += 1 {
                
                rem_idx : int = rand_int( 0, archive_count - 1 )
                // memcpy(archive[rem_idx], archive[archive_count-1], DIMENSION * sizeof(double));
                copy_slice( archive[ rem_idx ][ : ], archive[ archive_count - 1 ][ : DIMENSION ] )
                
                archive_count -= 1
            }
        }

        if success_count > 0 {
        
            total_improvement : f64 = 0.0
            for k : int = 0; k < success_count; k += 1 {
           
                total_improvement += fitness_improvements[ k ]
            }

            if total_improvement > 0 {
            
                weighted_F_num : f64 = 0.0
                weighted_F_den : f64 = 0.0
                weighted_CR : f64 = 0.0
                for k : int = 0; k < success_count; k += 1 {
                    
                    weight : f64 = fitness_improvements[ k ] / total_improvement
                    weighted_F_num += weight * successful_F[ k ] * successful_F[ k ]
                    weighted_F_den += weight * successful_F[ k ]
                    weighted_CR += weight * successful_CR[ k ]
                }
                memory_F[ memory_pos ] = ( weighted_F_den == 0 ) ? 0.5 : weighted_F_num / weighted_F_den
                memory_CR[ memory_pos ] = weighted_CR
                memory_pos = ( memory_pos + 1 ) % MEMORY_SIZE
            }
        }

        delete( successful_F )
        delete( successful_CR )
        delete( fitness_improvements )
        delete( sorted_indices )

        if generation % LOG_INTERVAL == 0 || evals >= MAX_EVALS {
            
            best_gen_fitness : f64 = fitness[ 0 ]
            for i : int = 1; i < POP_SIZE; i += 1 {
            
                if fitness[ i ] < best_gen_fitness {
                   
                   best_gen_fitness = fitness[ i ]
                }
            }
            fmt.printfln( "Gen: %10d | Evals: %9d/%d | Best Fitness: %.6e", generation, int( evals ), int( MAX_EVALS ), best_gen_fitness )
        }

        if evals >= MAX_EVALS {
           
            break
        }
    }

    best_idx : int = 0
    for i : int = 1; i < POP_SIZE; i += 1 {
        
        if fitness[ i ] < fitness[ best_idx ] {
           
           best_idx = i
        }
    }
    
    // memcpy(best_solution_out, population[best_idx], DIMENSION * sizeof(double));
    copy( best_solution_out, population[ best_idx ][ : DIMENSION ] )
    
    final_best_fitness : f64 = fitness[ best_idx ]

    delete( population )
    delete( fitness )
    delete( next_population )
    delete( next_fitness )
    delete( archive )

    return final_best_fitness
}

// 5. Main Execution Block
test_shade_ade_aesde_single_thread :: proc ( ) {
    
    // Seed the high-quality random number generator
    // seed_rng((uint64_t)time(NULL));

    seed : u64 = rand.uint64( )
    seed_rng( seed )
    
    fmt.printfln("Starting SHADE optimization ( using xoshiro256** RNG )...");
    fmt.printfln("Dimension: %d, Population: %d, Max Evals: %d\n", int( DIMENSION ), int( POP_SIZE ), int( MAX_EVALS ) )
    fmt.printfln("----------------------------------------------------------------------");

    // double* best_solution = malloc(DIMENSION * sizeof(double));
    
    best_solution : [ ]f64 = make( [ ]f64, DIMENSION )
    if best_solution == nil {
        
        fmt.printfln( "ERROR : in test_shade_ade_aesde_single_thread(), memory allocation failed!" )
        os.exit( -1 )
    }

    best_fitness : f64 = shade_optimizer( best_solution )

    fmt.printfln( "----------------------------------------------------------------------" )
    fmt.printfln( "\nOptimization finished!" )
    fmt.printfln( "Final Best Fitness Found: %.6e", best_fitness )
    fmt.printf( "Solution Vector ( first 10 elements, rounded to 3 decimal places ):\n[" )
    // for (int i = 0; i < (DIMENSION < 10 ? DIMENSION : 10); ++i) {
    //     printf("%.3f%s", best_solution[i], (i == (DIMENSION < 10 ? DIMENSION : 10) - 1) ? "" : ", ");
    // }
    
    for i : int = 0; i < DIMENSION; i += 1 {
        
        fmt.printf( "%.10f,", best_solution[ i ] )
    }
    
    fmt.printfln( "]" )

    delete( best_solution )
}
