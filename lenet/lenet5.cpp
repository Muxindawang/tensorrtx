#include "NvInfer.h"
#include "NvOnnxParser.h"
#include "cuda_runtime_api.h"
#include "logging.h"
#include <fstream>
#include <map>
#include <vector>
#include <chrono>
#include <cassert>
#include <iostream>
#include <memory>

// CUDA错误检查宏
#define CHECK(status) \
    do\
    {\
        auto ret = (status);\
        if (ret != 0)\
        {\
            std::cerr << "Cuda failure: " << ret << std::endl;\
            abort();\
        }\
    } while (0)

// 网络参数配置
static const int INPUT_H = 32;
static const int INPUT_W = 32;
static const int INPUT_C = 1;
static const int OUTPUT_SIZE = 10;

const char* INPUT_BLOB_NAME = "data";  // 需与ONNX模型输入名称一致
const char* OUTPUT_BLOB_NAME = "prob"; // 需与ONNX模型输出名称一致

using namespace nvinfer1;

// 日志对象
static Logger gLogger;


// Load weights from files shared with TensorRT samples.
// TensorRT weight files have a simple space delimited format:
// [type] [size] <data x size in hex>
std::map<std::string, Weights> loadWeights(const std::string file)
{
    std::cout << "Loading weights: " << file << std::endl;
    std::map<std::string, Weights> weightMap;

    // Open weights file
    std::ifstream input(file);
    assert(input.is_open() && "Unable to load weight file.");

    // Read number of weight blobs
    int32_t count;
    input >> count;
    assert(count > 0 && "Invalid weight map file.");

    while (count--)
    {
        Weights wt{DataType::kFLOAT, nullptr, 0};
        uint32_t size;

        // Read name and type of blob
        std::string name;
        input >> name >> std::dec >> size;
        wt.type = DataType::kFLOAT;

        // Load blob
        uint32_t* val = reinterpret_cast<uint32_t*>(malloc(sizeof(val) * size));
        for (uint32_t x = 0, y = size; x < y; ++x)
        {
            input >> std::hex >> val[x];
        }
        wt.values = val;
        
        wt.count = size;
        weightMap[name] = wt;
    }

    return weightMap;
}


// Creat the engine using only the API and not any parser.
void createLenetEngine(unsigned int maxBatchSize, DataType dt)
{
    // Create builder
    IBuilder* builder = createInferBuilder(gLogger);
    IBuilderConfig* config = builder->createBuilderConfig();
    const uint32_t explicitBatch = 1U << static_cast<uint32_t>(
        NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    INetworkDefinition* network = builder->createNetworkV2(explicitBatch);
    // Create input tensor of shape { 1, 32, 32 } with name INPUT_BLOB_NAME
    ITensor* data = network->addInput(INPUT_BLOB_NAME, dt, Dims4{maxBatchSize, 1, INPUT_H, INPUT_W});
    assert(data);

    // Add convolution layer with 6 outputs and a 5x5 filter.
    std::map<std::string, Weights> weightMap = loadWeights("../lenet5.wts");
    IConvolutionLayer* conv1 = network->addConvolutionNd(*data, 6, DimsHW{5, 5}, weightMap["conv1.weight"], weightMap["conv1.bias"]);
    assert(conv1);
    conv1->setStrideNd(DimsHW{1, 1});

    // Add activation layer using the ReLU algorithm.
    IActivationLayer* relu1 = network->addActivation(*conv1->getOutput(0), ActivationType::kRELU);
    assert(relu1);

    // Add max pooling layer with stride of 2x2 and kernel size of 2x2.
    IPoolingLayer* pool1 = network->addPoolingNd(*relu1->getOutput(0), PoolingType::kAVERAGE, DimsHW{2, 2});
    assert(pool1);
    pool1->setStrideNd(DimsHW{2, 2});

    // Add second convolution layer with 16 outputs and a 5x5 filter.
    IConvolutionLayer* conv2 = network->addConvolutionNd(*pool1->getOutput(0), 16, DimsHW{5, 5}, weightMap["conv2.weight"], weightMap["conv2.bias"]);
    assert(conv2);
    conv2->setStrideNd(DimsHW{1, 1});

    // Add activation layer using the ReLU algorithm.
    IActivationLayer* relu2 = network->addActivation(*conv2->getOutput(0), ActivationType::kRELU);
    assert(relu2);

    // Add second max pooling layer with stride of 2x2 and kernel size of 2x2>
    IPoolingLayer* pool2 = network->addPoolingNd(*relu2->getOutput(0), PoolingType::kAVERAGE, DimsHW{2, 2});
    assert(pool2);
    pool2->setStrideNd(DimsHW{2, 2});

    // Add fully connected layer
    IFullyConnectedLayer* fc1 = network->addFullyConnected(*pool2->getOutput(0), 120, weightMap["fc1.weight"], weightMap["fc1.bias"]);
    assert(fc1);

    // Add activation layer using the ReLU algorithm.
    IActivationLayer* relu3 = network->addActivation(*fc1->getOutput(0), ActivationType::kRELU);
    assert(relu3);

    // Add second fully connected layer
    IFullyConnectedLayer* fc2 = network->addFullyConnected(*relu3->getOutput(0), 84, weightMap["fc2.weight"], weightMap["fc2.bias"]);
    assert(fc2);

    // Add activation layer using the ReLU algorithm.
    IActivationLayer* relu4 = network->addActivation(*fc2->getOutput(0), ActivationType::kRELU);
    assert(relu4);

    // Add third fully connected layer
    IFullyConnectedLayer* fc3 = network->addFullyConnected(*relu4->getOutput(0), OUTPUT_SIZE, weightMap["fc3.weight"], weightMap["fc3.bias"]);
    assert(fc3);

    // Add softmax layer to determine the probability.
    ISoftMaxLayer* prob = network->addSoftMax(*fc3->getOutput(0));
    assert(prob);
    prob->getOutput(0)->setName(OUTPUT_BLOB_NAME);
    network->markOutput(*prob->getOutput(0));

    // Build engine
    builder->setMaxBatchSize(maxBatchSize);
    config->setMaxWorkspaceSize(16 << 20);
    ICudaEngine* engine = builder->buildEngineWithConfig(*network, *config);
    assert(engine != nullptr);
    // Don't need the network any more
    network->destroy();

    // Release host memory
    for (auto& mem : weightMap)
    {
        free((void*) (mem.second.values));
    }


    IHostMemory* modelStream = engine->serialize();
    std::ofstream p("lenet5.engine", std::ios::binary);
    if (!p) {
        std::cerr << "could not open plan output file" << std::endl;
        return;
    }
    p.write(reinterpret_cast<const char*>(modelStream->data()), modelStream->size());
    // Close everything down
    engine->destroy();
    config->destroy();
    builder->destroy();
    modelStream->destroy();

}



/**
 * 从ONNX模型创建TensorRT引擎
 * @param onnxModelPath ONNX模型路径
 * @param enginePath 输出引擎文件路径
 * @param maxBatchSize 最大批次大小
 * @param fp16 是否启用FP16精度
 */
void createEngineFromONNX(const std::string& onnxModelPath, 
                         const std::string& enginePath, 
                         int maxBatchSize, 
                         bool fp16 = false) {
    std::cout << "从ONNX模型创建TensorRT引擎: " << onnxModelPath << std::endl;

    // 创建构建器
    IBuilder* builder = createInferBuilder(gLogger);
    assert(builder != nullptr);

    // 显式批处理模式
    const uint32_t explicitBatch = 1U << static_cast<uint32_t>(
        NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    INetworkDefinition* network = builder->createNetworkV2(explicitBatch);
    assert(network != nullptr);

    // 创建ONNX解析器
    nvonnxparser::IParser* parser = nvonnxparser::createParser(*network, gLogger);
    assert(parser != nullptr);

    // 解析ONNX模型
    bool parsed = parser->parseFromFile(onnxModelPath.c_str(), static_cast<int>(ILogger::Severity::kINFO));
    if (!parsed) {
        std::cerr << "解析ONNX模型失败!" << std::endl;
        for (int i = 0; i < parser->getNbErrors(); ++i) {
            std::cerr << "解析错误: " << parser->getError(i)->desc() << std::endl;
        }
        exit(EXIT_FAILURE);
    }

    // 配置构建参数
    IBuilderConfig* config = builder->createBuilderConfig();
    assert(config != nullptr);
    config->setMaxWorkspaceSize(16 << 20);  // 16MB工作区

    // 启用FP16精度（如果支持）
    if (fp16 && builder->platformHasFastFp16()) {
        config->setFlag(BuilderFlag::kFP16);
        std::cout << "已启用FP16精度加速" << std::endl;
    }

    // 设置最大批次大小
    builder->setMaxBatchSize(maxBatchSize);

    // 构建引擎
    std::cout << "正在构建引擎..." << std::endl;
    ICudaEngine* engine = builder->buildEngineWithConfig(*network, *config);
    assert(engine != nullptr);

    // 序列化引擎
    IHostMemory* serializedEngine = engine->serialize();
    assert(serializedEngine != nullptr);

    // 保存引擎到文件
    std::ofstream ofs(enginePath, std::ios::binary);
    assert(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(serializedEngine->data()), serializedEngine->size());

    // 清理资源
    std::cout << "引擎已保存至: " << enginePath << std::endl;
    serializedEngine->destroy();
    engine->destroy();
    parser->destroy();
    network->destroy();
    config->destroy();
    builder->destroy();
}

/**
 * 加载序列化的引擎文件
 */
ICudaEngine* loadEngine(const std::string& enginePath) {
    std::cout << "加载引擎文件: " << enginePath << std::endl;

    // 读取引擎文件
    std::ifstream ifs(enginePath, std::ios::binary);
    assert(ifs.is_open());
    ifs.seekg(0, std::ios::end);
    size_t size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<char> engineData(size);
    ifs.read(engineData.data(), size);

    // 反序列化引擎
    auto* runtime = createInferRuntime(gLogger);
    assert(runtime != nullptr);
    ICudaEngine* engine = runtime->deserializeCudaEngine(engineData.data(), size, nullptr);
    assert(engine != nullptr);
    // engine->destroy();
    // runtime->destroy();

    return engine;
}

/**
 * 执行推理
 */
void doInference(IExecutionContext& context, float* input, float* output, int batchSize) {
    const ICudaEngine& engine = context.getEngine();
    assert(engine.getNbBindings() == 2);
    void* buffers[2];

    // 获取输入输出绑定索引
    const int inputIndex = engine.getBindingIndex(INPUT_BLOB_NAME);
    const int outputIndex = engine.getBindingIndex(OUTPUT_BLOB_NAME);

    // 分配设备内存
    CHECK(cudaMalloc(&buffers[inputIndex], batchSize * INPUT_C * INPUT_H * INPUT_W * sizeof(float)));
    CHECK(cudaMalloc(&buffers[outputIndex], batchSize * OUTPUT_SIZE * sizeof(float)));

    // 创建CUDA流
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));

    // 异步数据传输
    CHECK(cudaMemcpyAsync(buffers[inputIndex], input, 
        batchSize * INPUT_C * INPUT_H * INPUT_W * sizeof(float), 
        cudaMemcpyHostToDevice, stream));
    
    // 执行推理（显式批处理模式使用enqueueV2）
    context.enqueueV2(buffers, stream, nullptr);
    
    // 结果回传
    CHECK(cudaMemcpyAsync(output, buffers[outputIndex], 
        batchSize * OUTPUT_SIZE * sizeof(float), 
        cudaMemcpyDeviceToHost, stream));
    
    cudaStreamSynchronize(stream);

    // 清理资源
    cudaStreamDestroy(stream);
    CHECK(cudaFree(buffers[inputIndex]));
    CHECK(cudaFree(buffers[outputIndex]));
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "使用方法:" << std::endl;
        std::cerr << "./program -s <onnx_model> <engine_file>  // 从ONNX创建引擎" << std::endl;
        std::cerr << "./program -d <engine_file> <batch_size>  // 加载引擎并推理" << std::endl;
        return -1;
    }

    std::string onnxModel = "../lenet5.onnx";
    std::string engineFile = "lenet5.engine";
    // 模式1: 从ONNX模型创建引擎
    if (std::string(argv[1]) == "-s") {
        // createEngineFromONNX(onnxModel, engineFile, 1, true);
        createLenetEngine(1, DataType::kFLOAT);
        return 0;
    }
    // 模式2: 加载引擎并执行推理
    else if (std::string(argv[1]) == "-d") {
        int batchSize = 1;

        // 加载引擎
        ICudaEngine* engine = loadEngine(engineFile);
        assert(engine != nullptr);
        IExecutionContext* context = engine->createExecutionContext();
        assert(context != nullptr);

        // 准备输入数据（示例数据）
        float data[batchSize * INPUT_C * INPUT_H * INPUT_W];
        for (int i = 0; i < batchSize * INPUT_C * INPUT_H * INPUT_W; ++i) {
            data[i] = 1;
        }
        // 执行推理
        float output[batchSize * OUTPUT_SIZE];
        auto start = std::chrono::system_clock::now();
        
        // 多次推理以评估性能
        for (int i = 0; i < 100; ++i) {
            doInference(*context, data, output, batchSize);
        }
        
        auto end = std::chrono::system_clock::now();
        float elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        std::cout << "100次推理耗时: " << elapsed << "ms, 平均每次: " << elapsed / 100 << "ms" << std::endl;

        // 输出结果（前5个样本）
        std::cout << "\n推理结果 (前" << std::min(batchSize, 5) << "个样本):" << std::endl;
        for (int b = 0; b < std::min(batchSize, 5); ++b) {
            std::cout << "样本 " << b << ": ";
            for (int i = 0; i < OUTPUT_SIZE; ++i) {
                std::cout << output[b * OUTPUT_SIZE + i] << " ";
            }
            std::cout << std::endl;
        }

        // 清理资源
        context->destroy();
        engine->destroy();
        return 0;
    }
    else {
        std::cerr << "无效参数!" << std::endl;
        return -1;
    }
}
    