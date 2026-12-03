import { z } from 'zod';

// This is compiler type identity, independent of how a value crosses Wasm.
// Spelling follows the canonical declaration rather than the public typedef.
const nameSchema = z.object({ name: z.string() });
export const cSemanticTypeSchema = z.discriminatedUnion('kind', [
  nameSchema.extend({ kind: z.literal('builtin') }),
  nameSchema.extend({ kind: z.literal('record') }),
  nameSchema.extend({ kind: z.literal('enum') }),
  z.object({
    kind: z.enum(['pointer', 'lvalue_reference', 'rvalue_reference']),
    get target() {
      return cSemanticTypeSchema;
    },
  }),
  z.object({
    kind: z.literal('qualified'),
    qualifiers: z.array(z.enum(['const', 'volatile', 'restrict'])),
    get target() {
      return cSemanticTypeSchema;
    },
  }),
  z.object({
    kind: z.literal('array'),
    length: z.number().optional(),
    get element() {
      return cSemanticTypeSchema;
    },
  }),
  z.object({
    kind: z.literal('function'),
    convention: z.string(),
    variadic: z.boolean(),
    prototype: z.boolean(),
    exceptionSpec: z.string().optional(),
    get result() {
      return cSemanticTypeSchema;
    },
    get parameters() {
      return z.array(cSemanticTypeSchema);
    },
  }),
]);
export type CSemanticType = z.infer<typeof cSemanticTypeSchema>;
