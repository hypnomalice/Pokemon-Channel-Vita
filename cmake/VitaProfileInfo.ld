/* Retain the training records with --gc-sections and leave the Vita
 * executable metadata padding in VitaMetadataGap.ld intact. */
SECTIONS
{
    .gcov_info : ALIGN(4)
    {
        __gcov_info_start = .;
        KEEP(*(.gcov_info))
        __gcov_info_end = .;
    }
}
INSERT AFTER .rodata;
