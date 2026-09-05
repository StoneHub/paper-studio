import { MaterialSheet } from './MaterialTopology';

export type FoldSubset = {
  vertices_coords: number[][];
  edges_vertices: number[][];
  edges_assignment: string[];
  edges_foldAngle: number[];
  faces_vertices: number[][];
  faceOrders: Array<[number, number, number]>;
  file_frames: unknown[];
};

export function exportFoldSubset(sheet: MaterialSheet): FoldSubset {
  return {
    vertices_coords: sheet.vertices.map((vertex) => [round(vertex.uv.x), round(vertex.uv.y)]),
    edges_vertices: sheet.edges.map((edge) => [edge.a, edge.b]),
    edges_assignment: sheet.edges.map((edge) => {
      if (edge.kind !== 'crease' || edge.creaseId === null) {
        return 'F';
      }
      return sheet.creases[edge.creaseId]?.assignment ?? 'U';
    }),
    edges_foldAngle: sheet.edges.map((edge) => {
      if (edge.kind !== 'crease' || edge.creaseId === null) {
        return 0;
      }
      return radiansToDegrees(sheet.creases[edge.creaseId]?.targetAngle ?? 0);
    }),
    faces_vertices: sheet.faces.map((face) => [...face.vertices]),
    faceOrders: [],
    file_frames: [],
  };
}

function radiansToDegrees(radians: number): number {
  return round((radians * 180) / Math.PI);
}

function round(value: number): number {
  return Math.round(value * 100000) / 100000;
}
