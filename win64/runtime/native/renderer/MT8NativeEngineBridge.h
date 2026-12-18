/*
 * MT8 Full Native Integration Mandate (V14A167) — engine hub batch frontend.
 *
 * Engine hub overrides capture Vulkan-shaped state/draw operations into the
 * serialized MT8HubBatch stream (MT8NativeHubBatch.h). This bridge maps opaque
 * engine handle tokens (registered by the native guest creation layer) to
 * native Metal 4 renderer objects and records the batch directly with the
 * independent MT8NativeRenderer C ABI. No MoltenVK/Vulkan objects participate.
 *
 * Contract:
 *  - Register handles once when the native guest layer creates native resources.
 *  - record_hub_batch owns and frees `batch` (and batch->data) on both success
 *    and failure. Returning nonzero asks the engine capture layer to replay the
 *    original Vulkan stream through the legacy path; no draw/dispatch has been
 *    recorded natively in that case.
 */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "MT8NativeRenderer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void *MT8NREngineBridge;
struct MT8HubBatch;

int mt8nr_engine_bridge_create(MT8NRContext ctx, MT8NREngineBridge *out, char *err, size_t err_cap);
void mt8nr_engine_bridge_destroy(MT8NREngineBridge bridge);

int mt8nr_engine_bridge_register_pipeline(MT8NREngineBridge bridge, uint64_t token, MT8NRPipeline pipeline);
int mt8nr_engine_bridge_unregister_pipeline(MT8NREngineBridge bridge, uint64_t token);
int mt8nr_engine_bridge_register_descriptor_set(MT8NREngineBridge bridge, uint64_t token, MT8NRDescriptorSet set);
int mt8nr_engine_bridge_unregister_descriptor_set(MT8NREngineBridge bridge, uint64_t token);
int mt8nr_engine_bridge_register_buffer(MT8NREngineBridge bridge, uint64_t token, MT8NRBuffer buffer);
int mt8nr_engine_bridge_unregister_buffer(MT8NREngineBridge bridge, uint64_t token);
int mt8nr_engine_bridge_register_command(MT8NREngineBridge bridge, uint64_t token, MT8NRCommand cmd);
int mt8nr_engine_bridge_unregister_command(MT8NREngineBridge bridge, uint64_t token);

/* Match MT8BridgeRecordHubBatchFn shape (cmd token first, batch second) minus
 * the bridge table pointer; returns 0 when the batch was recorded natively. */
int mt8nr_engine_bridge_record_hub_batch(MT8NREngineBridge bridge, uint64_t vk_command_buffer,
                                         struct MT8HubBatch *batch);

#ifdef __cplusplus
}
#endif
