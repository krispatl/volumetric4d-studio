#ifndef V4D_CAPTURE_DATA_INCLUDED
#define V4D_CAPTURE_DATA_INCLUDED
// Preserve the complete row layout while keeping each binding below mobile limits.
StructuredBuffer<float4> _Data;
StructuredBuffer<float4> _DataTail;
uint _DataSplit;
float4 ReadCaptureData(uint index) {
    if (index < _DataSplit) return _Data[index];
    return _DataTail[index - _DataSplit];
}
#endif
