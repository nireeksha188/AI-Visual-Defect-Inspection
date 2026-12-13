import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 180000,
});

export function resolveImageUrl(imageUrl) {
  if (!imageUrl) return '';
  if (imageUrl.startsWith('http://') || imageUrl.startsWith('https://')) {
    return imageUrl;
  }
  return `${API_BASE_URL}${imageUrl}`;
}

export const inspectionApi = {
  getModelStatus: () => apiClient.get('/api/model/status').then((r) => r.data),
  reloadModel: () => apiClient.post('/api/model/reload').then((r) => r.data),
  getDashboard: () => apiClient.get('/api/dashboard').then((r) => r.data),
  getAnalytics: () => apiClient.get('/api/analytics').then((r) => r.data),
  listInspections: (params = {}) =>
    apiClient.get('/api/inspections', { params }).then((r) => r.data),
  getInspectionDetail: (batchId) =>
    apiClient.get(`/api/inspections/${batchId}`).then((r) => r.data),
  deleteInspection: (batchId) =>
    apiClient.delete(`/api/inspections/${batchId}`).then((r) => r.data),
  exportInspection: async (batchId, format = 'csv', batchName = '') => {
    const response = await apiClient.get(`/api/inspections/${batchId}/export`, {
      params: { format },
      responseType: 'blob',
    });

    const disposition = response.headers?.['content-disposition'] || '';
    const match = disposition.match(/filename="?([^";\n]+)"?/i);
    const safeName = (batchName || `inspection_batch_${batchId}`)
      .trim()
      .replace(/[^A-Za-z0-9._-]+/g, '_')
      .replace(/^[._]+|[._]+$/g, '');
    const filename =
      match?.[1] || `${safeName || `inspection_batch_${batchId}`}.${format}`;

    const blobUrl = URL.createObjectURL(response.data);
    const link = document.createElement('a');
    link.href = blobUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
  },
  runInspection: (
    files,
    { inspectionType = 'Screw Body', batchName, notes, onUploadProgress } = {}
  ) => {
    const formData = new FormData();
    files.forEach((file) => {
      formData.append('files', file);
    });
    formData.append('inspection_type', inspectionType);
    if (batchName && batchName.trim()) {
      formData.append('batch_name', batchName.trim());
    }
    if (notes && notes.trim()) {
      formData.append('notes', notes.trim());
    }
    return apiClient
      .post('/api/inspections/predict', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        onUploadProgress,
      })
      .then((r) => r.data);
  },
};
