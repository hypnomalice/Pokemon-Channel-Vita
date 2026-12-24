/* vita-elf-create appends SCE metadata to the executable segment. Keep an
 * address gap before writable data regardless of the current code size. */
SECTIONS
{
    . = ALIGN(0x1000);
    . += 0x1000;
}
INSERT AFTER .eh_frame;
