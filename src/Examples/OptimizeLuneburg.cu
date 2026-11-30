#include "MediumType/VoxelMedium.cuh"
#include "MediumType/LuneburgLens.h"

#include "Simulation/Ray.cuh"
#include "Simulation/Tracer.cuh"
#include "Simulation/OptimizableMedium.cuh"

#include "Optimization/LossType/LuneburgLoss.cuh"
#include "Optimization/AdjointStateSolver.cuh"
#include "Optimization/OptimizationTypes.cuh"

#include "Utils/Utils.cuh"

#include <cuda_runtime.h>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/constants.hpp>

#include <matplot/matplot.h>

#include <array>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

// ============================================================
// CUDA utilities
// ============================================================

void saveForwardVisualization(
    const VoxelMedium& medium,
    const LuneburgLens& idealLens,
    const Tracer& tracer,
    const std::filesystem::path& outputPath,
    int iteration,
    int fieldResolution,
    cudaStream_t stream
);

namespace {


// ============================================================
// Kernel: project parameters outside the lens
// ============================================================

__global__
void projectOutsideLensKernel(
    double* parameters,
    uint3 resolution,
    double3 origin,
    double3 voxelSize,
    double3 sphereCenter,
    double sphereRadius,
    std::size_t count
)
{
    const std::size_t idx =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= count)
        return;

    const std::size_t i = idx % resolution.x;
    const std::size_t j = (idx / resolution.x) % resolution.y;
    const std::size_t k = idx / (resolution.x * resolution.y);

    const double3 p = make_double3(
        origin.x + static_cast<double>(i) * voxelSize.x,
        origin.y + static_cast<double>(j) * voxelSize.y,
        origin.z + static_cast<double>(k) * voxelSize.z
    );

    const double3 relative = sub3(p, sphereCenter);

    if (normSquared3(relative) > sphereRadius * sphereRadius)
        parameters[idx] = 1.0;
}

// ============================================================
// Kernel: mask gradient outside the lens
// ============================================================

__global__
void maskOutsideGradientKernel(
    double* gradient,
    uint3 resolution,
    double3 origin,
    double3 voxelSize,
    double3 sphereCenter,
    double sphereRadius,
    std::size_t count
)
{
    const std::size_t idx =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= count)
        return;

    const std::size_t i = idx % resolution.x;
    const std::size_t j = (idx / resolution.x) % resolution.y;
    const std::size_t k = idx / (resolution.x * resolution.y);

    const double3 p = make_double3(
        origin.x + static_cast<double>(i) * voxelSize.x,
        origin.y + static_cast<double>(j) * voxelSize.y,
        origin.z + static_cast<double>(k) * voxelSize.z
    );

    const double3 relative = sub3(p, sphereCenter);

    if (normSquared3(relative) > sphereRadius * sphereRadius)
        gradient[idx] = 0.0;
}

// ============================================================
// Kernel: extract terminal states from DeviceTraceResult
// ============================================================

__global__
void extractTerminalStatesKernel(
    const DeviceTraceResult* results,
    double3* finalPositions,
    double3* finalDirections,
    std::size_t rayCount
)
{
    const std::size_t idx =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= rayCount)
        return;

    finalPositions[idx] = results[idx].finalPosition;
    finalDirections[idx] = results[idx].finalDirection;
}

// ============================================================
// Kernel: count incomplete rays
// ============================================================

__global__
void countIncompleteRaysKernel(
    const DeviceTraceResult* results,
    unsigned int* invalidCount,
    std::size_t rayCount
)
{
    const std::size_t idx =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= rayCount)
        return;

    if (!results[idx].completed)
        atomicAdd(invalidCount, 1u);
}


// ============================================================
// Host-side projection wrappers
// ============================================================

void projectOutsideLens(
    VoxelMedium& medium,
    const double3& center,
    double radius,
    cudaStream_t stream
)
{
    const glm::uvec3 res = medium.resolution();
    const glm::dvec3 voxelSize = medium.voxelSize();

    const glm::dvec3 origin(-1.0, -1.0, -1.0);

    const std::size_t count = medium.parameterCountHost();

    const uint3 deviceResolution = make_uint3(
        res.x, res.y, res.z
    );

    const double3 deviceOrigin = toDouble3(origin);
    const double3 deviceVoxelSize = toDouble3(voxelSize);

    projectOutsideLensKernel<<<
        blocksFor(count),
        BLOCK_SIZE,
        0,
        stream
    >>>(
        medium.deviceParameters(),
        deviceResolution,
        deviceOrigin,
        deviceVoxelSize,
        center,
        radius,
        count
    );

    checkKernel("projectOutsideLensKernel");
}

void maskOutsideGradient(
    VoxelMedium& medium,
    double* deviceGradient,
    const double3& center,
    double radius,
    cudaStream_t stream
)
{
    const glm::uvec3 res = medium.resolution();
    const glm::dvec3 voxelSize = medium.voxelSize();

    const glm::dvec3 origin(-1.0, -1.0, -1.0);

    const std::size_t count = medium.parameterCountHost();

    maskOutsideGradientKernel<<<
        blocksFor(count),
        BLOCK_SIZE,
        0,
        stream
    >>>(
        deviceGradient,
        make_uint3(res.x, res.y, res.z),
        toDouble3(origin),
        toDouble3(voxelSize),
        center,
        radius,
        count
    );

    checkKernel("maskOutsideGradientKernel");
}

// ============================================================
// Ray generation
// ============================================================

constexpr double TRAINING_RAY_PI =
    3.14159265358979323846;

constexpr double TRAINING_RAY_MAX_RADIAL = 0.98;

struct RayBundleBasis
{
    double3 incoming;
    double3 tangent;
    double3 bitangent;
};

struct TrainingRay {
    Ray ray;
    double3 incomingDirection;
};

glm::dvec3 randomUnitVector(std::mt19937_64& rng)
{
    std::normal_distribution<double> normal(0.0, 1.0);

    glm::dvec3 v(
        normal(rng),
        normal(rng),
        normal(rng)
    );

    return glm::normalize(v);
}

constexpr int TRAINING_RAY_RESOLUTION = 64;
constexpr int RAY_BUNDLE_COUNT = 6;

std::array<RayBundleBasis, RAY_BUNDLE_COUNT>
generateRayBundleBases(std::uint64_t seed)
{
    const glm::dvec3 principalDirections[RAY_BUNDLE_COUNT] = {
        { 1.0,  0.0,  0.0},
        {-1.0,  0.0,  0.0},
        { 0.0,  1.0,  0.0},
        { 0.0, -1.0,  0.0},
        { 0.0,  0.0,  1.0},
        { 0.0,  0.0, -1.0}
    };

    std::mt19937_64 rng(seed);

    const glm::dvec3 randomAxis = randomUnitVector(rng);

    std::uniform_real_distribution<double> angleDistribution(
        0.0,
        2.0 * TRAINING_RAY_PI
    );

    const double rotationAngle = angleDistribution(rng);

    const glm::dquat rotation = glm::angleAxis(
        rotationAngle,
        randomAxis
    );

    std::array<RayBundleBasis, RAY_BUNDLE_COUNT> bases;

    for (int d = 0; d < RAY_BUNDLE_COUNT; ++d)
    {
        const glm::dvec3 incoming =
            glm::normalize(rotation * principalDirections[d]);

        const glm::dvec3 helper =
            std::abs(incoming.x) < 0.9
                ? glm::dvec3(1.0, 0.0, 0.0)
                : glm::dvec3(0.0, 1.0, 0.0);

        const glm::dvec3 tangent =
            glm::normalize(glm::cross(incoming, helper));

        const glm::dvec3 bitangent =
            glm::normalize(glm::cross(incoming, tangent));

        bases[d].incoming = toDouble3(incoming);
        bases[d].tangent = toDouble3(tangent);
        bases[d].bitangent = toDouble3(bitangent);
    }

    return bases;
}

// ------------------------------------------------------------
// RNG stateless para CUDA
// ------------------------------------------------------------

__device__ __forceinline__
unsigned long long mixBits64(unsigned long long x)
{
    x += 0x9e3779b97f4a7c15ULL;

    x = (x ^ (x >> 30)) *
        0xbf58476d1ce4e5b9ULL;

    x = (x ^ (x >> 27)) *
        0x94d049bb133111ebULL;

    return x ^ (x >> 31);
}

__device__ __forceinline__
double randomUniform01(
    unsigned long long seed,
    unsigned long long index,
    unsigned long long dimension
)
{
    unsigned long long key =
        seed ^
        (index * 0x9e3779b97f4a7c15ULL) ^
        (dimension * 0xbf58476d1ce4e5b9ULL);

    const unsigned long long bits = mixBits64(key);

    // 53 bits de precisión para un double en [0,1).
    return static_cast<double>(bits >> 11) *
           (1.0 / 9007199254740992.0);
}

// ------------------------------------------------------------
// Generación de candidatos
//
// Cada hilo genera un punto del disco y hasta seis rayos.
//
// Layout temporal:
// candidateIdx * RAY_BUNDLE_COUNT + directionIdx
//
// Los rayos inválidos no se compactan todavía.
// ------------------------------------------------------------



__global__
void generateTrainingRayCandidatesKernel(
    Ray* candidateRays,
    double3* candidateDirections,
    unsigned char* validMask,
    const RayBundleBasis* bases,
    int resolution,
    int spp,
    double radius,
    double startEpsilon,
    unsigned long long seed,
    int candidateCount
)
{
    const int candidateIdx =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (candidateIdx >= candidateCount)
        return;

    // --------------------------------------------------------
    // 1. Reconstruir la celda y el sample dentro de ella
    // --------------------------------------------------------

    const int cellIdx = candidateIdx / spp;

    const int i = cellIdx / resolution;
    const int j = cellIdx % resolution;

    const double cellSize =
        2.0 * TRAINING_RAY_MAX_RADIAL / resolution;

    const double u = randomUniform01(
        seed,
        static_cast<unsigned long long>(candidateIdx),
        0
    );

    const double v = randomUniform01(
        seed,
        static_cast<unsigned long long>(candidateIdx),
        1
    );

    const double x =
        -TRAINING_RAY_MAX_RADIAL +
        (static_cast<double>(i) + u) * cellSize;

    const double y =
        -TRAINING_RAY_MAX_RADIAL +
        (static_cast<double>(j) + v) * cellSize;

    // --------------------------------------------------------
    // 2. Comprobar si el punto pertenece al disco
    // --------------------------------------------------------

    const bool insideDisk =
        x * x + y * y <=
        TRAINING_RAY_MAX_RADIAL * TRAINING_RAY_MAX_RADIAL;

    // --------------------------------------------------------
    // 3. Generar los seis rayos
    // --------------------------------------------------------

    for (int d = 0; d < RAY_BUNDLE_COUNT; ++d)
    {
        const int rayIdx =
            candidateIdx * RAY_BUNDLE_COUNT + d;

        // Siempre escribimos la máscara.
        validMask[rayIdx] = 0;

        if (!insideDisk)
            continue;

        const RayBundleBasis basis = bases[d];

        const double3 incoming = basis.incoming;
        const double3 tangent = basis.tangent;
        const double3 bitangent = basis.bitangent;

        // ----------------------------------------------------
        // Offset del rayo en el plano perpendicular
        // ----------------------------------------------------

        const double offsetX =
            radius * (
                x * tangent.x +
                y * bitangent.x
            );

        const double offsetY =
            radius * (
                x * tangent.y +
                y * bitangent.y
            );

        const double offsetZ =
            radius * (
                x * tangent.z +
                y * bitangent.z
            );

        // ----------------------------------------------------
        // Intersección con el cubo [-1,1]^3
        // ----------------------------------------------------

        double tEnter = -1.0e30;
        double tExit = 1.0e30;

        bool intersects = true;

        // Eje X
        if (fabs(incoming.x) < 1e-12)
        {
            if (offsetX < -1.0 || offsetX > 1.0)
                intersects = false;
        }
        else
        {
            double t0 = (-1.0 - offsetX) / incoming.x;
            double t1 = ( 1.0 - offsetX) / incoming.x;

            if (t0 > t1)
            {
                const double tmp = t0;
                t0 = t1;
                t1 = tmp;
            }

            tEnter = fmax(tEnter, t0);
            tExit = fmin(tExit, t1);
        }

        // Eje Y
        if (fabs(incoming.y) < 1e-12)
        {
            if (offsetY < -1.0 || offsetY > 1.0)
                intersects = false;
        }
        else
        {
            double t0 = (-1.0 - offsetY) / incoming.y;
            double t1 = ( 1.0 - offsetY) / incoming.y;

            if (t0 > t1)
            {
                const double tmp = t0;
                t0 = t1;
                t1 = tmp;
            }

            tEnter = fmax(tEnter, t0);
            tExit = fmin(tExit, t1);
        }

        // Eje Z
        if (fabs(incoming.z) < 1e-12)
        {
            if (offsetZ < -1.0 || offsetZ > 1.0)
                intersects = false;
        }
        else
        {
            double t0 = (-1.0 - offsetZ) / incoming.z;
            double t1 = ( 1.0 - offsetZ) / incoming.z;

            if (t0 > t1)
            {
                const double tmp = t0;
                t0 = t1;
                t1 = tmp;
            }

            tEnter = fmax(tEnter, t0);
            tExit = fmin(tExit, t1);
        }

        if (!intersects ||
            tEnter > tExit ||
            tExit < 0.0)
        {
            continue;
        }

        // ----------------------------------------------------
        // 4. Posición inicial
        // ----------------------------------------------------

        const double tStart = tEnter + startEpsilon;

        Ray ray{};

        ray.position = make_double3(
            offsetX + tStart * incoming.x,
            offsetY + tStart * incoming.y,
            offsetZ + tStart * incoming.z
        );

        ray.direction = incoming;

        candidateRays[rayIdx] = ray;
        candidateDirections[rayIdx] = incoming;

        validMask[rayIdx] = 1;
    }
}

__global__
void compactTrainingRaysKernel(
    const Ray* candidateRays,
    const double3* candidateDirections,
    const unsigned char* validMask,

    Ray* outputRays,
    double3* outputDirections,

    unsigned int* outputCount,

    int candidateRayCount
)
{
    const int idx =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= candidateRayCount)
        return;

    if (!validMask[idx])
        return;

    const unsigned int dst =
        atomicAdd(outputCount, 1u);

    outputRays[dst] = candidateRays[idx];

    outputDirections[dst] =
        candidateDirections[idx];
}

void generateTrainingRaysGPU(
    double radius,
    int spp,
    double startEpsilon,
    std::uint64_t seed,

    Ray* d_rays,
    double3* d_initialDirections,

    Ray* d_candidateRays,
    double3* d_candidateDirections,
    unsigned char* d_validMask,

    RayBundleBasis* d_bases,
    unsigned int* d_rayCount,

    std::size_t rayCapacity,
    std::size_t& rayCount,

    cudaStream_t stream
)
{
    if (spp <= 0)
        throw std::runtime_error("spp must be positive");

    const std::size_t candidateCount =
        static_cast<std::size_t>(
            TRAINING_RAY_RESOLUTION
        ) *
        TRAINING_RAY_RESOLUTION *
        spp;

    const std::size_t candidateRayCount =
        candidateCount * RAY_BUNDLE_COUNT;

    if (candidateRayCount > rayCapacity)
    {
        throw std::runtime_error(
            "Training ray capacity is too small"
        );
    }

    if (candidateRayCount >
        static_cast<std::size_t>(
            std::numeric_limits<int>::max()
        ))
    {
        throw std::runtime_error(
            "Training ray count exceeds int range"
        );
    }

    // --------------------------------------------------------
    // 1. Bases de los seis haces
    // --------------------------------------------------------

    const auto hostBases =
        generateRayBundleBases(seed);

    checkCuda(
        cudaMemcpyAsync(
            d_bases,
            hostBases.data(),
            sizeof(RayBundleBasis) * RAY_BUNDLE_COUNT,
            cudaMemcpyHostToDevice,
            stream
        ),
        "upload ray bundle bases"
    );

    // --------------------------------------------------------
    // 2. Reset del contador
    // --------------------------------------------------------

    checkCuda(
        cudaMemsetAsync(
            d_rayCount,
            0,
            sizeof(unsigned int),
            stream
        ),
        "reset compacted ray count"
    );

    // --------------------------------------------------------
    // 3. Generación de candidatos
    // --------------------------------------------------------

    constexpr int threads = BLOCK_SIZE;

    const int candidateBlocks =
        static_cast<int>(
            (candidateCount + threads - 1) / threads
        );

    generateTrainingRayCandidatesKernel<<<
        candidateBlocks,
        threads,
        0,
        stream
    >>>(
        d_candidateRays,
        d_candidateDirections,
        d_validMask,
        d_bases,
        TRAINING_RAY_RESOLUTION,
        spp,
        radius,
        startEpsilon,
        static_cast<unsigned long long>(seed),
        static_cast<int>(candidateCount)
    );

    checkKernel("generateTrainingRayCandidatesKernel");

    // --------------------------------------------------------
    // 4. Compactación
    // --------------------------------------------------------

    const int candidateRayBlocks =
        static_cast<int>(
            (candidateRayCount + threads - 1) / threads
        );

    compactTrainingRaysKernel<<<
        candidateRayBlocks,
        threads,
        0,
        stream
    >>>(
        d_candidateRays,
        d_candidateDirections,
        d_validMask,
        d_rays,
        d_initialDirections,
        d_rayCount,
        static_cast<int>(candidateRayCount)
    );

    checkKernel("compactTrainingRaysKernel");

    // --------------------------------------------------------
    // 5. Descargar únicamente el contador
    // --------------------------------------------------------

    unsigned int hostRayCount = 0;

    checkCuda(
        cudaMemcpyAsync(
            &hostRayCount,
            d_rayCount,
            sizeof(unsigned int),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "download compacted ray count"
    );

    // Necesario porque el resto del pipeline recibe rayCount
    // como argumento desde CPU.
    checkCuda(
        cudaStreamSynchronize(stream),
        "synchronize ray generation and compaction"
    );

    rayCount = static_cast<std::size_t>(hostRayCount);

    if (rayCount == 0 || rayCount > rayCapacity)
    {
        throw std::runtime_error(
            "Invalid compacted ray count: " +
            std::to_string(rayCount)
        );
    }
}

std::vector<TrainingRay> generateTrainingRays(
    double radius,
    int spp,
    double startEpsilon,
    std::uint64_t seed
)
{
    constexpr double maxRadial = 0.98;
    constexpr double PI = 3.14159265358979323846;

    if (spp <= 0)
        return {};

    // --------------------------------------------------------
    // 1. Direcciones principales
    // --------------------------------------------------------

    const glm::dvec3 principalDirections[6] = {
        glm::dvec3( 1.0,  0.0,  0.0),
        glm::dvec3(-1.0,  0.0,  0.0),
        glm::dvec3( 0.0,  1.0,  0.0),
        glm::dvec3( 0.0, -1.0,  0.0),
        glm::dvec3( 0.0,  0.0,  1.0),
        glm::dvec3( 0.0,  0.0, -1.0)
    };

    std::mt19937_64 rng(seed);

    std::uniform_real_distribution<double> uniform01(0.0, 1.0);

    // --------------------------------------------------------
    // 2. Rotación aleatoria global
    // --------------------------------------------------------

    const glm::dvec3 randomAxis = randomUnitVector(rng);

    std::uniform_real_distribution<double> angleDistribution(
        0.0, 2.0 * PI
    );

    const double rotationAngle = angleDistribution(rng);

    const glm::dquat rotation = glm::angleAxis(
        rotationAngle,
        randomAxis
    );

    // --------------------------------------------------------
    // 3. Grilla cartesiana con jitter
    // --------------------------------------------------------

    // Resolución equivalente a nbins del código Python.
    // Se puede modificar independientemente de spp.
    constexpr int resolution = TRAINING_RAY_RESOLUTION;

    const double cellSize =
        2.0 * maxRadial / resolution;

    std::vector<glm::dvec2> diskPoints;

    // Cantidad máxima de muestras:
    // resolution * resolution * spp.
    const std::size_t maxCandidates =
        static_cast<std::size_t>(resolution) *
        resolution *
        spp;

    diskPoints.reserve(
        static_cast<std::size_t>(
            maxCandidates * 0.80
        )
    );

    // --------------------------------------------------------
    // 4. Generación de muestras estratificadas
    // --------------------------------------------------------

    for (int i = 0; i < resolution; ++i)
    {
        for (int j = 0; j < resolution; ++j)
        {
            for (int s = 0; s < spp; ++s)
            {
                const double x =
                    -maxRadial +
                    (i + uniform01(rng)) * cellSize;

                const double y =
                    -maxRadial +
                    (j + uniform01(rng)) * cellSize;

                // Recorte circular.
                if (x * x + y * y > maxRadial * maxRadial)
                    continue;

                diskPoints.emplace_back(x, y);
            }
        }
    }

    // --------------------------------------------------------
    // 5. Construcción de rayos
    // --------------------------------------------------------

    std::vector<TrainingRay> rays;

    rays.reserve(diskPoints.size() * 6);

    for (const glm::dvec3& principal : principalDirections)
    {
        const glm::dvec3 incoming =
            glm::normalize(rotation * principal);

        const glm::dvec3 helper =
            std::abs(incoming.x) < 0.9
                ? glm::dvec3(1.0, 0.0, 0.0)
                : glm::dvec3(0.0, 1.0, 0.0);

        const glm::dvec3 tangent =
            glm::normalize(glm::cross(incoming, helper));

        const glm::dvec3 bitangent =
            glm::normalize(glm::cross(incoming, tangent));

        for (const glm::dvec2& p : diskPoints)
        {
            const glm::dvec3 offset =
                radius * (
                    p.x * tangent +
                    p.y * bitangent
                );

            double tEnter =
                -std::numeric_limits<double>::infinity();

            double tExit =
                std::numeric_limits<double>::infinity();

            for (int axis = 0; axis < 3; ++axis)
            {
                const double o = offset[axis];
                const double d = incoming[axis];

                if (std::abs(d) < 1e-12)
                {
                    if (o < -1.0 || o > 1.0)
                    {
                        throw std::runtime_error(
                            "Ray does not intersect the medium cube"
                        );
                    }

                    continue;
                }

                double t0 = (-1.0 - o) / d;
                double t1 = ( 1.0 - o) / d;

                if (t0 > t1)
                    std::swap(t0, t1);

                tEnter = std::max(tEnter, t0);
                tExit = std::min(tExit, t1);
            }

            if (tEnter > tExit || tExit < 0.0)
            {
                throw std::runtime_error(
                    "Invalid ray-cube intersection"
                );
            }

            const glm::dvec3 position =
                offset + (tEnter + startEpsilon) * incoming;

            TrainingRay trainingRay;

            trainingRay.ray.position = toDouble3(position);
            trainingRay.ray.direction = toDouble3(incoming);
            trainingRay.incomingDirection = toDouble3(incoming);

            rays.push_back(trainingRay);
        }
    }

    return rays;
}



std::size_t calculateRayCapacity(int spp)
{
    if (spp <= 0)
        throw std::invalid_argument("spp must be positive");

    return static_cast<std::size_t>(RAY_BUNDLE_COUNT) *
           TRAINING_RAY_RESOLUTION *
           TRAINING_RAY_RESOLUTION *
           spp;
}



// ============================================================
// Save loss history
// ============================================================

void saveLossHistory(
    const std::vector<double>& losses,
    const fs::path& outputDirectory
)
{
    const fs::path csvPath =
        outputDirectory / "loss_history.csv";

    std::ofstream csv(csvPath);

    if (!csv)
        throw std::runtime_error("Could not create loss_history.csv");

    csv << "iteration,loss\n";

    for (std::size_t i = 0; i < losses.size(); ++i)
        csv << i << "," << std::setprecision(16) << losses[i] << "\n";

    csv.close();

    using namespace matplot;

    std::vector<double> iterations(losses.size());

    for (std::size_t i = 0; i < losses.size(); ++i)
        iterations[i] = static_cast<double>(i);

    auto fig = figure(true);

    plot(iterations, losses)->line_width(2);

    xlabel("Iteration");
    ylabel("Mean loss");
    title("Optimization loss");
    grid(on);

    fig->save(
        (outputDirectory / "loss_history.png").string()
    );
}

} // anonymous namespace

// ============================================================
// Main optimization routine
// ============================================================

int main()
{
    try {

        // ----------------------------------------------------
        // Configuration
        // ----------------------------------------------------

        constexpr double radius = 1.0;

        int samplesPerPixel = 2;

        constexpr int maxIterations = 2000;
        constexpr int saveEvery = 100;
        constexpr int refineEvery = 400;
        constexpr int showEvery = 50;

        constexpr double learningRate = 1e-3;
        constexpr double convergenceTolerance = 1e-9;
        constexpr int convergencePatience = 30;

        constexpr int fieldResolution = 150;

        constexpr double rayStartEpsilon = 1e-5;

        constexpr double xMin = -1.0;
        constexpr double xMax =  1.0;

        const glm::dvec3 mediumOrigin(
            xMin, xMin, xMin
        );

        const glm::dvec3 mediumSize(
            xMax - xMin,
            xMax - xMin,
            xMax - xMin
        );

        const glm::uvec3 mediumResolution(
            8, 8, 8
        );

        const double3 lensCenter =
            make_double3(0.0, 0.0, 0.0);

        const std::size_t candidateCount =
            static_cast<std::size_t>(TRAINING_RAY_RESOLUTION) *
            TRAINING_RAY_RESOLUTION *
            samplesPerPixel;

        // Capacidad máxima: todos los candidatos generan seis rayos.
        const std::size_t rayCapacity =
            candidateCount * RAY_BUNDLE_COUNT;

        std::size_t rayCount = 0;

        // ----------------------------------------------------
        // CUDA device
        // ----------------------------------------------------

        int deviceCount = 0;

        checkCuda(
            cudaGetDeviceCount(&deviceCount),
            "cudaGetDeviceCount"
        );

        if (deviceCount == 0)
            throw std::runtime_error("No CUDA device found");

        int device = 0;

        checkCuda(
            cudaSetDevice(device),
            "cudaSetDevice"
        );

        cudaDeviceProp properties{};

        checkCuda(
            cudaGetDeviceProperties(&properties, device),
            "cudaGetDeviceProperties"
        );

        std::cout
            << "Using CUDA device: "
            << properties.name
            << "\n";

        std::cout
            << "Initial ray count: "
            << rayCount
            << "\n";

        // ----------------------------------------------------
        // Output directory
        // ----------------------------------------------------

        const fs::path outputDirectory =
            "output/luneburg_optimization";

        fs::create_directories(outputDirectory);

        // ----------------------------------------------------
        // CUDA stream
        // ----------------------------------------------------

        cudaStream_t stream = nullptr;

        checkCuda(
            cudaStreamCreateWithFlags(
                &stream,
                cudaStreamNonBlocking
            ),
            "cudaStreamCreateWithFlags"
        );

        // ----------------------------------------------------
        // Medium
        // ----------------------------------------------------

        VoxelMedium medium(
            mediumOrigin,
            mediumSize,
            mediumResolution,
            1.0
        );

        std::size_t parameterCount =
            medium.parameterCountHost();

        std::cout
            << "Voxel parameters: "
            << parameterCount
            << "\n";

        // Initial projection
        projectOutsideLens(
            medium,
            lensCenter,
            radius,
            stream
        );

        // ----------------------------------------------------
        // Host & device buffers
        // ----------------------------------------------------

        DeviceBuffer<Ray> d_rays(rayCapacity);
        DeviceBuffer<double3> d_initialDirections(rayCapacity);

        DeviceBuffer<Ray> d_candidateRays(rayCapacity);
        DeviceBuffer<double3> d_candidateDirections(rayCapacity);
        DeviceBuffer<unsigned char> d_validMask(rayCapacity);
        DeviceBuffer<RayBundleBasis> d_rayBases(RAY_BUNDLE_COUNT);
        DeviceBuffer<unsigned int> d_rayCount(1);

        DeviceBuffer<DeviceTraceResult> d_traceResults(rayCapacity);

        DeviceBuffer<double3> d_finalPositions(rayCapacity);
        DeviceBuffer<double3> d_finalDirections(rayCapacity);

        DeviceBuffer<double> d_losses(rayCapacity);

        DeviceBuffer<double3> d_deltaX(rayCapacity);
        DeviceBuffer<double3> d_deltaV(rayCapacity);

        DeviceBuffer<double> d_parameterGradient(parameterCount);

        DeviceBuffer<double> d_meanLoss(1);
        DeviceBuffer<unsigned int> d_invalidCount(1);

        // ----------------------------------------------------
        // Components
        // ----------------------------------------------------

        TracerConfig tracerConfig;

        tracerConfig.stepSize = 2e-1;
        tracerConfig.maxSteps = 1000;

        Tracer tracer(tracerConfig);

        SolverConfig adjointConfig;

        adjointConfig.stepSize = tracerConfig.stepSize;
        adjointConfig.maxSteps = 1000;

        AdjointStateSolver adjointSolver(adjointConfig);

        LuneburgLoss lossFunction(
            lensCenter,
            radius
        );

        AdamConfig adamConfig;

        adamConfig.learningRate = learningRate;
        adamConfig.beta1 = 0.9;
        adamConfig.beta2 = 0.999;
        adamConfig.epsilon = 1e-8;

        Adam optimizer(adamConfig);
        optimizer.initialize(parameterCount);

        LuneburgLens idealLens(
            radius,
            glm::dvec3(0.0, 0.0, 0.0)
        );

        // ----------------------------------------------------
        // Optimization loop
        // ----------------------------------------------------

        std::vector<double> lossHistory;

        lossHistory.reserve(maxIterations);

        int stableIterations = 0;

        double previousLoss =
            std::numeric_limits<double>::infinity();

        const Medium* deviceMedium =
            static_cast<const Medium*>(medium.deviceObject());

        const OptimizableMedium* deviceOptimizableMedium =
            static_cast<const OptimizableMedium*>(
                medium.deviceObject()
            );

        for (int iteration = 0;
             iteration < maxIterations;
             ++iteration) {

            // ------------------------------------------------
            // Refinamiento cada N iteraciones
            // ------------------------------------------------

            if (iteration > 0 && iteration % refineEvery == 0) {

                checkCuda(
                    cudaStreamSynchronize(stream),
                    "synchronize before medium refinement"
                );

                const glm::uvec3 currentRes = medium.resolution();
                const glm::uvec3 nextRes = currentRes * 2u;

                medium.refine(nextRes);

                parameterCount = medium.parameterCountHost();
                deviceMedium = static_cast<const Medium*>(medium.deviceObject());
                deviceOptimizableMedium =
                    static_cast<const OptimizableMedium*>(medium.deviceObject());

                d_parameterGradient = DeviceBuffer<double>(parameterCount);

                // Reducir learning rate al refinar para evitar picos en grillas finas
                adamConfig.learningRate *= 0.5;
                optimizer.setLearningRate(adamConfig.learningRate);
                optimizer.initialize(parameterCount);

                // Actualizar dt y maxSteps proporcionalmente al tamaño de celda
                tracerConfig.stepSize *= 0.5;
                tracerConfig.maxSteps *= 2;
                tracer = Tracer(tracerConfig);

                adjointConfig.stepSize = tracerConfig.stepSize;
                adjointConfig.maxSteps *= 2;
                adjointSolver = AdjointStateSolver(adjointConfig);

                projectOutsideLens(
                    medium,
                    lensCenter,
                    radius,
                    stream
                );

                stableIterations = 0;

                std::cout
                    << "Refined voxel grid at step " << iteration
                    << " -> resolution: "
                    << nextRes.x << "x" << nextRes.y << "x" << nextRes.z
                    << " (" << parameterCount << " parameters)"
                    << ", rays=" << rayCount
                    << ", dt=" << tracerConfig.stepSize
                    << ", lr=" << adamConfig.learningRate << "\n";
            }

            // ------------------------------------------------
            // Generar y subir rayos en cada iteración
            // ------------------------------------------------
            /*
            checkCuda(
                cudaStreamSynchronize(stream),
                "synchronize before uploading new iteration rays"
            );
            */

            // ------------------------------------------------
            // Generar rayos en GPU y compactarlos
            // ------------------------------------------------

            generateTrainingRaysGPU(
                radius,
                samplesPerPixel,
                rayStartEpsilon,

                42ULL + static_cast<std::uint64_t>(iteration),

                // Buffers definitivos.
                d_rays.get(),
                d_initialDirections.get(),

                // Buffers temporales.
                d_candidateRays.get(),
                d_candidateDirections.get(),
                d_validMask.get(),

                // Bases y contador.
                d_rayBases.get(),
                d_rayCount.get(),

                rayCapacity,
                rayCount,

                stream
            );

            // ------------------------------------------------
            // Forward tracing
            // ------------------------------------------------

            tracer.forward(
                d_rays.get(),
                d_traceResults.get(),
                deviceMedium,
                rayCount,
                stream
            );

            // ------------------------------------------------
            // Validate forward trajectories
            // ------------------------------------------------

            checkCuda(
                cudaMemsetAsync(
                    d_invalidCount.get(),
                    0,
                    sizeof(unsigned int),
                    stream
                ),
                "reset invalid ray counter"
            );

            countIncompleteRaysKernel<<<
                blocksFor(rayCount),
                BLOCK_SIZE,
                0,
                stream
            >>>(
                d_traceResults.get(),
                d_invalidCount.get(),
                rayCount
            );

            checkKernel("countIncompleteRaysKernel");

            // ------------------------------------------------
            // Extract final states
            // ------------------------------------------------

            extractTerminalStatesKernel<<<
                blocksFor(rayCount),
                BLOCK_SIZE,
                0,
                stream
            >>>(
                d_traceResults.get(),
                d_finalPositions.get(),
                d_finalDirections.get(),
                rayCount
            );

            checkKernel("extractTerminalStatesKernel");

            // ------------------------------------------------
            // Evaluate terminal loss
            // ------------------------------------------------

            lossFunction.evaluate(
                d_initialDirections.get(),
                d_finalPositions.get(),
                d_finalDirections.get(),
                rayCount,
                d_losses.get(),
                d_deltaX.get(),
                d_deltaV.get(),
                d_meanLoss.get(),
                stream
            );

            // ------------------------------------------------
            // Read scalar diagnostics
            // ------------------------------------------------


            if (iteration % showEvery == 0) {
                double meanLoss = 0.0;
                unsigned int invalidCount = 0;

                checkCuda(
                    cudaMemcpyAsync(
                        &meanLoss,
                        d_meanLoss.get(),
                        sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream
                    ),
                    "download mean loss"
                );

                checkCuda(
                    cudaMemcpyAsync(
                        &invalidCount,
                        d_invalidCount.get(),
                        sizeof(unsigned int),
                        cudaMemcpyDeviceToHost,
                        stream
                    ),
                    "download invalid ray count"
                );

                checkCuda(
                    cudaStreamSynchronize(stream),
                    "synchronize loss evaluation"
                );

                if (invalidCount > 0) {
                    throw std::runtime_error(
                        "Forward tracing failed for " +
                        std::to_string(invalidCount) +
                        " rays"
                    );
                }

                if (!std::isfinite(meanLoss)) {
                    throw std::runtime_error(
                        "Non-finite loss encountered"
                    );
                }

                lossHistory.push_back(meanLoss);

                std::cout
                    << "Iteration "
                    << std::setw(5) << iteration
                    << " | loss = "
                    << std::setprecision(12)
                    << meanLoss
                    << "\n";
            
            }

            // ------------------------------------------------
            // Visualization
            // ------------------------------------------------

            if (iteration % saveEvery == 0) {

                const fs::path imagePath =
                    outputDirectory /
                    (
                        "forward_" +
                        std::to_string(iteration) +
                        ".png"
                    );

                saveForwardVisualization(
                    medium,
                    idealLens,
                    tracer,
                    imagePath,
                    iteration,
                    fieldResolution,
                    stream
                );
            }

            // ------------------------------------------------
            // Parameter gradient initialization
            // ------------------------------------------------

            checkCuda(
                cudaMemsetAsync(
                    d_parameterGradient.get(),
                    0,
                    parameterCount * sizeof(double),
                    stream
                ),
                "zero parameter gradient"
            );

            // ------------------------------------------------
            // Adjoint backward pass
            // ------------------------------------------------

            adjointSolver.backward(
                d_traceResults.get(),
                d_deltaX.get(),
                d_deltaV.get(),
                d_parameterGradient.get(),
                deviceOptimizableMedium,
                rayCount,
                stream
            );

            // ------------------------------------------------
            // Mask gradient outside the lens
            // ------------------------------------------------

            maskOutsideGradient(
                medium,
                d_parameterGradient.get(),
                lensCenter,
                radius,
                stream
            );

            // ------------------------------------------------
            // Adam update
            // ------------------------------------------------

            optimizer.step(
                medium.deviceParameters(),
                d_parameterGradient.get(),
                parameterCount,
                stream
            );

            // ------------------------------------------------
            // Project parameters outside the lens
            // ------------------------------------------------

            projectOutsideLens(
                medium,
                lensCenter,
                radius,
                stream
            );
        }

        // ----------------------------------------------------
        // Final synchronization
        // ----------------------------------------------------

        checkCuda(
            cudaStreamSynchronize(stream),
            "final optimization synchronization"
        );

        // ----------------------------------------------------
        // Final visualization
        // ----------------------------------------------------

        saveForwardVisualization(
            medium,
            idealLens,
            tracer,
            outputDirectory / "forward_final.png",
            static_cast<int>(lossHistory.size()),
            fieldResolution,
            stream
        );

        // ----------------------------------------------------
        // Loss history
        // ----------------------------------------------------

        saveLossHistory(
            lossHistory,
            outputDirectory
        );

        // ----------------------------------------------------
        // Save optimized parameters
        // ----------------------------------------------------

        const std::vector<double> optimizedParameters =
            medium.downloadParameters();

        std::ofstream parametersFile(
            outputDirectory / "optimized_parameters.csv"
        );

        if (!parametersFile)
            throw std::runtime_error(
                "Could not create optimized_parameters.csv"
            );

        parametersFile << "index,eta\n";

        for (std::size_t i = 0;
             i < optimizedParameters.size();
             ++i) {

            parametersFile
                << i << ","
                << std::setprecision(16)
                << optimizedParameters[i]
                << "\n";
        }

        parametersFile.close();

        // ----------------------------------------------------
        // Cleanup
        // ----------------------------------------------------

        checkCuda(
            cudaStreamSynchronize(stream),
            "synchronize before cleanup"
        );

        checkCuda(
            cudaStreamDestroy(stream),
            "cudaStreamDestroy"
        );

        std::cout
            << "\nOptimization completed.\n"
            << "Output directory: "
            << outputDirectory
            << "\n";

        return 0;
    }
    catch (const std::exception& e) {

        std::cerr
            << "Optimization error: "
            << e.what()
            << "\n";

        return 1;
    }
}