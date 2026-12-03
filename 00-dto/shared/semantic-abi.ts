import { z } from 'zod';
import { cSemanticTypeSchema } from '#dto-internal/shared/semantic-type';

// Static C contracts travel with the compiled target's metadata. The runtime
// ABI consumes a projection without these declarations.
export const semanticAbiSchema = z.object({
  version: z.literal(1),
  functions: z.record(z.string(), z.object({
    declaration: cSemanticTypeSchema,
    bridge: cSemanticTypeSchema.optional(),
  })),
  records: z.record(z.string(), z.object({
    type: cSemanticTypeSchema,
    fields: z.record(z.string(), cSemanticTypeSchema),
  })),
  aliases: z.record(z.string(), cSemanticTypeSchema),
  enumConstants: z.record(z.string(), cSemanticTypeSchema),
});

export type SemanticAbi = z.infer<typeof semanticAbiSchema>;
