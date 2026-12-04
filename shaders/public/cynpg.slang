// SPDX-License-Identifier: MIT
module cynpg;
__exported import cynpg_math;
import cynnl;

// Aabb::normalizePosition: (p - lower) / (upper - lower) clamped to [0,1]; a non-finite component maps
// to 0.5.
public float3 cynpgNormalizePosition(float3 p,float3 lower,float3 upper) {
    float3 t=(p-lower)/(upper-lower);
    return float3(isfinite(t.x)?saturate(t.x):.5,isfinite(t.y)?saturate(t.y):.5,isfinite(t.z)?saturate(t.z):.5);
}
// encodeQuery for an inline query: normalized position, then the unit normal when desc.inputDim == 6
// (Balanced/Ultra). lower/upper are InlineBindings::bounds (NpgConfig::bounds).
public void cynpgEncodeInlineInput(CynnlInlineEvalDesc desc,float3 lower,float3 upper,float3 position,float3 normal,
    out float inputVector[CYNNL_MAX_HIDDEN]) {
    for(uint j=0;j<CYNNL_MAX_HIDDEN;++j) inputVector[j]=0;
    float3 p=cynpgNormalizePosition(position,lower,upper);inputVector[0]=p.x;inputVector[1]=p.y;inputVector[2]=p.z;
    if(desc.inputDim==6){float3 n=cynpgNormalize(normal);inputVector[3]=n.x;inputVector[4]=n.y;inputVector[5]=n.z;}
}
// Inline guide query on the CyNNL 0.3 inline contract (cynnl_inline_eval): bind the descriptor and the
// five FP16 buffers returned by VkNpgSession::inlineBindings() (InlinePath::Fp16 order), without copying.
// Dimensions, per-network strides and activation parameters all come from `desc`, so they always match
// the batched path. Universal FP16 evaluator; batched dispatches delegate backend selection to CyNNL.
public CynpgMixture cynpgQueryInlineFp16(
    CynnlInlineEvalDesc desc,uint lobeCount,float kmax,float inputVector[CYNNL_MAX_HIDDEN],
    StructuredBuffer<CynnlEncodingSliceDesc> slices,StructuredBuffer<CynnlGridLevelDesc> levels,
    ByteAddressBuffer encodingHalf,StructuredBuffer<CynnlLayerDesc> layers,ByteAddressBuffer weightsHalf) {
    float activation[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineFp16(desc,0,slices,levels,encodingHalf,layers,weightsHalf,inputVector,activation);
    float raw[48];for(uint j=0;j<48;++j) raw[j]=j<5*lobeCount?activation[j]:0;
    return cynpgDecodeVmf(raw,lobeCount,kmax);
}
