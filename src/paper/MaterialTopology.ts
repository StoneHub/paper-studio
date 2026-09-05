import * as THREE from 'three';

export type VertexId = number;
export type EdgeId = number;
export type FaceId = number;
export type CreaseId = number;

export type EdgeKind = 'boundary' | 'panel' | 'crease' | 'triangulation';
export type CreaseAssignment = 'M' | 'V' | 'U';

export type MaterialVertex = {
  id: VertexId;
  uv: THREE.Vector2;
  x: THREE.Vector3;
  xPrev: THREE.Vector3;
  invMass: number;
};

export type MaterialEdge = {
  id: EdgeId;
  a: VertexId;
  b: VertexId;
  kind: EdgeKind;
  creaseId: CreaseId | null;
};

export type MaterialFace = {
  id: FaceId;
  vertices: [VertexId, VertexId, VertexId];
};

export type MaterialCrease = {
  id: CreaseId;
  edgeIds: EdgeId[];
  assignment: CreaseAssignment;
  currentAngle: number;
  targetAngle: number;
  restAngle: number;
  stiffness: number;
  damping: number;
};

export type MaterialSheet = {
  vertices: MaterialVertex[];
  edges: MaterialEdge[];
  faces: MaterialFace[];
  creases: MaterialCrease[];
};

export function createRectangularSheetTopology(columns: number, rows: number, width: number, height: number): MaterialSheet {
  const vertices: MaterialVertex[] = [];
  const faces: MaterialFace[] = [];
  const edgeMap = new Map<string, MaterialEdge>();

  for (let row = 0; row <= rows; row += 1) {
    const v = row / rows;
    const z = (v - 0.5) * height;
    for (let col = 0; col <= columns; col += 1) {
      const u = col / columns;
      const x = (u - 0.5) * width;
      const position = new THREE.Vector3(x, 0, z);
      vertices.push({
        id: vertices.length,
        uv: new THREE.Vector2(u, v),
        x: position.clone(),
        xPrev: position.clone(),
        invMass: 1,
      });
    }
  }

  const addEdge = (a: VertexId, b: VertexId, kind: EdgeKind): void => {
    const key = edgeKey(a, b);
    const existing = edgeMap.get(key);
    if (existing) {
      if (existing.kind !== 'boundary' && kind === 'boundary') {
        existing.kind = kind;
      }
      return;
    }
    edgeMap.set(key, {
      id: edgeMap.size,
      a,
      b,
      kind,
      creaseId: null,
    });
  };

  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < columns; col += 1) {
      const a = row * (columns + 1) + col;
      const b = a + 1;
      const c = a + columns + 1;
      const d = c + 1;
      faces.push({ id: faces.length, vertices: [a, c, b] });
      faces.push({ id: faces.length, vertices: [b, c, d] });
      addEdge(a, c, 'panel');
      addEdge(c, b, 'triangulation');
      addEdge(b, a, 'panel');
      addEdge(b, c, 'triangulation');
      addEdge(c, d, 'panel');
      addEdge(d, b, 'panel');
    }
  }

  for (let col = 0; col < columns; col += 1) {
    addEdge(col, col + 1, 'boundary');
    const bottom = rows * (columns + 1) + col;
    addEdge(bottom, bottom + 1, 'boundary');
  }
  for (let row = 0; row < rows; row += 1) {
    const left = row * (columns + 1);
    const right = left + columns;
    addEdge(left, left + columns + 1, 'boundary');
    addEdge(right, right + columns + 1, 'boundary');
  }

  return {
    vertices,
    edges: [...edgeMap.values()],
    faces,
    creases: [],
  };
}

function edgeKey(a: VertexId, b: VertexId): string {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}
